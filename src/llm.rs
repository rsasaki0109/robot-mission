//! Words the grammar does not know, read by a language model.
//!
//! [`parse_command`](crate::parse_command) and
//! [`parse_errand`](crate::parse_errand) are small and deterministic: "go
//! to the bedroom upstairs" parses, "could you pop up and grab me
//! something to read from the kids' room" does not. Here Claude rewrites
//! such text into the same [`Command`] / [`Errand`] values, constrained to
//! the building's own [`Vocabulary`] by a JSON schema (structured outputs),
//! and the answer is checked against that vocabulary before anything is
//! planned: the model chooses words, the mission layer still resolves and
//! plans them.
//!
//! [`parse_steps`] tries the grammar first; [`interpret`] asks the model
//! only when the grammar fails. Building the request ([`request_body`]) and
//! reading the answer ([`steps_from_response`]) need no network; sending
//! it ([`ClaudeParser`]) needs the `llm` feature and an `ANTHROPIC_API_KEY`.

use std::collections::BTreeSet;

use serde_json::{json, Value};

use crate::language::FLOOR_TARGET;
use crate::{
    parse_command, parse_errand, split_sequence, Building, Command, Deliver, Errand,
    FloorQualifier, MissionError,
};

/// The model asked by default.
pub const DEFAULT_MODEL: &str = "claude-opus-5-5";

/// The Messages API endpoint.
pub const API_URL: &str = "https://api.anthropic.com/v1/messages";

/// One step of what was asked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// Go somewhere.
    Go(Command),
    /// Fetch something and take it somewhere.
    Fetch(Errand),
}

/// The words a building has: its room names, its object categories and its
/// floors. The model may use only these.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Vocabulary {
    /// Room names, e.g. "bedroom".
    pub rooms: Vec<String>,
    /// Object categories, e.g. "book".
    pub objects: Vec<String>,
    /// How many floors.
    pub floors: usize,
}

/// Categories that are the building itself, not something to go to.
const STRUCTURE: &[&str] = &[
    "wall",
    "floor",
    "ceiling",
    "unknown",
    "door frame",
    "window frame",
    "door/window frame",
    "recessed wall",
    "compound wall",
    "wall panel",
    "ceiling dome",
    "ceiling lower",
];

impl Vocabulary {
    /// The vocabulary of `building`.
    #[must_use]
    pub fn of(building: &Building) -> Self {
        let rooms: BTreeSet<String> = building
            .rooms
            .iter()
            .filter(|r| r.name != "room")
            .map(|r| r.name.clone())
            .collect();
        let objects: BTreeSet<String> = building
            .objects
            .iter()
            .map(|o| o.category.to_ascii_lowercase())
            .filter(|c| !STRUCTURE.contains(&c.as_str()))
            .collect();
        Self {
            rooms: rooms.into_iter().collect(),
            objects: objects.into_iter().collect(),
            floors: building.floors.len(),
        }
    }

    fn has_room(&self, w: &str) -> bool {
        self.rooms.iter().any(|r| r == w)
    }

    fn has_object(&self, w: &str) -> bool {
        self.objects.iter().any(|o| o == w)
    }

    /// Whether every word of `steps` is one of this building's: then the
    /// grammar has read the text and no model is needed.
    #[must_use]
    pub fn knows(&self, steps: &[Step]) -> bool {
        let command = |c: &Command| {
            self.check_target(&c.target).is_ok()
                && c.in_room.as_deref().is_none_or(|r| self.has_room(r))
                && c.near.as_deref().is_none_or(|n| self.has_object(n))
        };
        steps.iter().all(|s| match s {
            Step::Go(c) => command(c),
            Step::Fetch(e) => {
                command(&e.item)
                    && match &e.deliver {
                        Deliver::Me => true,
                        Deliver::To(c) => command(c),
                    }
            }
        })
    }

    fn check_target(&self, w: &str) -> Result<(), MissionError> {
        if w == FLOOR_TARGET || self.has_room(w) || self.has_object(w) {
            Ok(())
        } else {
            Err(MissionError::Parse(format!(
                "the model named \"{w}\", which this building does not have"
            )))
        }
    }
}

/// What was asked, as steps: the grammar ([`parse_command`],
/// [`parse_errand`], [`split_sequence`]) only. The grammar takes whatever
/// words are left as the target; [`Vocabulary::knows`] tells whether they
/// are the building's.
///
/// # Errors
///
/// [`MissionError::Parse`] for the first step the grammar cannot read.
pub fn parse_steps(text: &str) -> Result<Vec<Step>, MissionError> {
    split_sequence(text)
        .iter()
        .map(|s| match parse_errand(s) {
            Ok(e) => Ok(Step::Fetch(e)),
            Err(_) => parse_command(s).map(Step::Go),
        })
        .collect()
}

/// The system prompt: what the robot can do and the building's words.
fn system_prompt(v: &Vocabulary) -> String {
    format!(
        "You turn what a person says to a legged robot in a building into steps for its \
         mission planner. The robot can go to a room, an object or a floor, and it can \
         fetch an object and take it to a place or back to the person.\n\n\
         Use only these words for targets, rooms and objects; map anything else the person \
         says onto the closest of them (\"the loo\" is a bathroom, \"something to read\" a \
         book, \"the kids' room\" a bedroom), or, if nothing fits, set understood to false \
         and say why in note.\n\
         Rooms: {}.\n\
         Objects: {}.\n\
         Floors: {} (0 is the ground floor). To go to a floor itself, the target is \"floor\" \
         with floor \"number\".\n\n\
         For each step: action \"go\" or \"fetch\"; target (room or object name, or \
         \"floor\"); floor \"any\", \"up\" (above where the person is), \"down\" or \"number\" \
         with floor_number; ordinal, 0 for the nearest match, 1 for the second; in_room, a \
         room name the target must be in, or \"\"; near, an object name the target must be \
         nearest to, or \"\". For a fetch, deliver_to is \"\" to bring it back to the person, \
         or a room or object name, with deliver_floor as for floor. Keep the person's order \
         of steps. Put any assumption you made in note.",
        v.rooms.join(", "),
        v.objects.join(", "),
        v.floors,
    )
}

/// The JSON schema the answer must follow.
fn schema() -> Value {
    let floor = json!({"type": "string", "enum": ["any", "up", "down", "number"]});
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["understood", "note", "steps"],
        "properties": {
            "understood": {"type": "boolean"},
            "note": {"type": "string"},
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": [
                        "action", "target", "floor", "floor_number", "ordinal",
                        "in_room", "near", "deliver_to", "deliver_floor",
                        "deliver_floor_number"
                    ],
                    "properties": {
                        "action": {"type": "string", "enum": ["go", "fetch"]},
                        "target": {"type": "string"},
                        "floor": floor,
                        "floor_number": {"type": "integer"},
                        "ordinal": {"type": "integer"},
                        "in_room": {"type": "string"},
                        "near": {"type": "string"},
                        "deliver_to": {"type": "string"},
                        "deliver_floor": floor,
                        "deliver_floor_number": {"type": "integer"}
                    }
                }
            }
        }
    })
}

/// The Messages API request for `text` in a building with vocabulary `v`:
/// adaptive thinking at low effort (a short mapping task), the answer
/// constrained to [`schema`] by structured outputs, and server-side
/// fallbacks should the model decline.
#[must_use]
pub fn request_body(text: &str, v: &Vocabulary, model: &str) -> Value {
    json!({
        "model": model,
        "max_tokens": 4096,
        "thinking": {"type": "adaptive"},
        "output_config": {
            "effort": "low",
            "format": {"type": "json_schema", "schema": schema()}
        },
        "fallbacks": "default",
        "system": system_prompt(v),
        "messages": [{"role": "user", "content": text}]
    })
}

fn floor_of(kind: &str, number: i64) -> Result<FloorQualifier, MissionError> {
    Ok(match kind {
        "any" => FloorQualifier::Any,
        "up" => FloorQualifier::Up,
        "down" => FloorQualifier::Down,
        "number" => FloorQualifier::Floor(
            usize::try_from(number).map_err(|_| MissionError::Parse(format!("floor {number}")))?,
        ),
        other => return Err(MissionError::Parse(format!("floor kind \"{other}\""))),
    })
}

/// Reads the steps from a Messages API response to [`request_body`], and
/// checks every word against `v`.
///
/// # Errors
///
/// [`MissionError::Parse`] if the model declined, did not understand
/// (with its note), or named something the building does not have.
pub fn steps_from_response(response: &Value, v: &Vocabulary) -> Result<Vec<Step>, MissionError> {
    let bad = |m: &str| MissionError::Parse(m.to_string());
    if response["stop_reason"] == "refusal" {
        return Err(bad("the model declined"));
    }
    let text = response["content"]
        .as_array()
        .and_then(|c| c.iter().find(|b| b["type"] == "text"))
        .and_then(|b| b["text"].as_str())
        .ok_or_else(|| bad("no text in the model's answer"))?;
    let answer: Value =
        serde_json::from_str(text).map_err(|e| bad(&format!("answer is not JSON: {e}")))?;
    if answer["understood"] != true {
        return Err(MissionError::Parse(format!(
            "not understood: {}",
            answer["note"].as_str().unwrap_or("")
        )));
    }
    let word = |s: &Value, k: &str| s[k].as_str().unwrap_or("").trim().to_ascii_lowercase();
    let opt = |w: String| (!w.is_empty()).then_some(w);
    let steps = answer["steps"]
        .as_array()
        .ok_or_else(|| bad("no steps"))?
        .iter()
        .map(|s| {
            let target = word(s, "target");
            v.check_target(&target)?;
            let in_room = opt(word(s, "in_room"));
            if let Some(r) = &in_room {
                if !v.has_room(r) {
                    return Err(bad(&format!("no room called \"{r}\"")));
                }
            }
            let near = opt(word(s, "near"));
            if let Some(n) = &near {
                if !v.has_object(n) {
                    return Err(bad(&format!("no object called \"{n}\"")));
                }
            }
            let command = Command {
                target,
                floor: floor_of(&word(s, "floor"), s["floor_number"].as_i64().unwrap_or(0))?,
                ordinal: usize::try_from(s["ordinal"].as_i64().unwrap_or(0)).unwrap_or(0),
                in_room,
                near,
            };
            match word(s, "action").as_str() {
                "go" => Ok(Step::Go(command)),
                "fetch" => {
                    let to = word(s, "deliver_to");
                    let deliver = if to.is_empty() || to == "me" {
                        Deliver::Me
                    } else {
                        v.check_target(&to)?;
                        Deliver::To(Command {
                            target: to,
                            floor: floor_of(
                                &word(s, "deliver_floor"),
                                s["deliver_floor_number"].as_i64().unwrap_or(0),
                            )?,
                            ordinal: 0,
                            in_room: None,
                            near: None,
                        })
                    };
                    Ok(Step::Fetch(Errand {
                        item: command,
                        deliver,
                    }))
                }
                a => Err(bad(&format!("action \"{a}\""))),
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    if steps.is_empty() {
        return Err(bad("no steps"));
    }
    Ok(steps)
}

/// Sends [`request_body`] to the Messages API.
#[cfg(feature = "llm")]
#[derive(Clone)]
pub struct ClaudeParser {
    api_key: String,
    /// The model asked.
    pub model: String,
    /// The endpoint.
    pub url: String,
}

#[cfg(feature = "llm")]
impl std::fmt::Debug for ClaudeParser {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClaudeParser")
            .field("model", &self.model)
            .field("url", &self.url)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "llm")]
impl ClaudeParser {
    /// A parser with the key in `ANTHROPIC_API_KEY` and [`DEFAULT_MODEL`].
    ///
    /// # Errors
    ///
    /// [`MissionError::Invalid`] if the key is not set.
    pub fn from_env() -> Result<Self, MissionError> {
        let api_key = std::env::var("ANTHROPIC_API_KEY")
            .ok()
            .filter(|k| !k.is_empty())
            .ok_or_else(|| MissionError::Invalid("ANTHROPIC_API_KEY is not set".into()))?;
        Ok(Self {
            api_key,
            model: DEFAULT_MODEL.into(),
            url: API_URL.into(),
        })
    }

    /// Asks the model for the steps of `text` in a building with
    /// vocabulary `v`.
    ///
    /// # Errors
    ///
    /// [`MissionError::Invalid`] for a failed request; otherwise as
    /// [`steps_from_response`].
    pub fn steps(&self, text: &str, v: &Vocabulary) -> Result<Vec<Step>, MissionError> {
        let response = ureq::post(&self.url)
            .set("x-api-key", &self.api_key)
            .set("anthropic-version", "2026-10-21")
            .set("anthropic-beta", "server-side-fallback-2026-07-01")
            .send_json(request_body(text, v, &self.model));
        let body: Value = match response {
            Ok(r) => r
                .into_json()
                .map_err(|e| MissionError::Invalid(format!("Claude API answer: {e}")))?,
            Err(ureq::Error::Status(code, r)) => {
                let detail = r.into_string().unwrap_or_default();
                return Err(MissionError::Invalid(format!(
                    "Claude API: HTTP {code}: {detail}"
                )));
            }
            Err(e) => return Err(MissionError::Invalid(format!("Claude API: {e}"))),
        };
        steps_from_response(&body, v)
    }
}

/// The steps of `text`: by the grammar, or, if it cannot read the text or
/// reads words the building does not have and `parser` is given, by the
/// model.
///
/// # Errors
///
/// The grammar's error without a parser; the model's otherwise.
#[cfg(feature = "llm")]
pub fn interpret(
    text: &str,
    building: &Building,
    parser: Option<&ClaudeParser>,
) -> Result<Vec<Step>, MissionError> {
    let v = Vocabulary::of(building);
    match (parse_steps(text), parser) {
        (Ok(steps), _) if v.knows(&steps) => Ok(steps),
        (grammar, None) => grammar,
        (_, Some(p)) => p.steps(text, &v),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab() -> Vocabulary {
        Vocabulary {
            rooms: vec!["bathroom".into(), "bedroom".into(), "kitchen".into()],
            objects: vec!["book".into(), "plush toy".into(), "towel".into()],
            floors: 2,
        }
    }

    /// A response shaped as the Messages API returns one: thinking, then
    /// the structured answer as text. Hand-written for the test, not a
    /// recorded model answer.
    fn response(answer: &Value) -> Value {
        json!({
            "type": "message",
            "role": "assistant",
            "stop_reason": "end_turn",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "x"},
                {"type": "text", "text": answer.to_string()}
            ]
        })
    }

    fn step(action: &str, target: &str, floor: &str, in_room: &str, to: &str) -> Value {
        json!({
            "action": action, "target": target, "floor": floor, "floor_number": 0,
            "ordinal": 0, "in_room": in_room, "near": "", "deliver_to": to,
            "deliver_floor": "any", "deliver_floor_number": 0
        })
    }

    #[test]
    fn grammar_first() {
        let steps = parse_steps("go to the kitchen, then bring me the book from upstairs").unwrap();
        assert!(matches!(&steps[0], Step::Go(c) if c.target == "kitchen"));
        assert!(matches!(&steps[1], Step::Fetch(e) if e.item.target == "book"));
        assert!(vocab().knows(&steps));
        // Read, but not in this building's words: the model's turn.
        let steps = parse_steps("could you grab me something to read from the kids' room").unwrap();
        assert!(!vocab().knows(&steps));
    }

    #[test]
    fn request_has_the_vocabulary_and_the_schema() {
        let body = request_body("grab me something to read", &vocab(), DEFAULT_MODEL);
        assert_eq!(body["model"], DEFAULT_MODEL);
        assert_eq!(body["output_config"]["format"]["type"], "json_schema");
        let system = body["system"].as_str().unwrap();
        assert!(system.contains("Rooms: bathroom, bedroom, kitchen."));
        assert!(system.contains("plush toy"));
        assert_eq!(body["messages"][0]["content"], "grab me something to read");
    }

    #[test]
    fn reads_and_checks_the_answer() {
        let v = vocab();
        let answer = json!({
            "understood": true,
            "note": "something to read: a book; the kids' room: a bedroom",
            "steps": [step("fetch", "book", "up", "bedroom", "")]
        });
        let steps = steps_from_response(&response(&answer), &v).unwrap();
        let Step::Fetch(e) = &steps[0] else {
            panic!("a fetch")
        };
        assert_eq!(e.item.target, "book");
        assert_eq!(e.item.floor, FloorQualifier::Up);
        assert_eq!(e.item.in_room.as_deref(), Some("bedroom"));
        assert_eq!(e.deliver, Deliver::Me);
        // A word the building does not have is refused, not planned.
        let answer = json!({
            "understood": true, "note": "",
            "steps": [step("go", "garage", "any", "", "")]
        });
        assert!(steps_from_response(&response(&answer), &v).is_err());
        let answer = json!({"understood": false, "note": "no garden here", "steps": []});
        let e = steps_from_response(&response(&answer), &v).unwrap_err();
        assert!(e.to_string().contains("no garden here"));
        let refused = json!({"stop_reason": "refusal", "content": []});
        assert!(steps_from_response(&refused, &v).is_err());
    }
}
