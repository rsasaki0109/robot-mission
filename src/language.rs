//! Goals in words: a small, deterministic command grammar.

use serde::{Deserialize, Serialize};

use crate::MissionError;

/// Which floors a goal may be on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FloorQualifier {
    /// Any floor.
    Any,
    /// A floor above the robot's ("upstairs").
    Up,
    /// A floor below ("downstairs").
    Down,
    /// One floor, 0 for the ground floor.
    Floor(usize),
}

/// A parsed command: what to go to, and on which floors.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Command {
    /// A room name ("bedroom") or an object category ("bed").
    pub target: String,
    /// Floor words in the command.
    pub floor: FloorQualifier,
    /// "the second bedroom": 1 for the second nearest (0-based).
    #[serde(default)]
    pub ordinal: usize,
    /// "the table in the kitchen": a room name the target must be in.
    #[serde(default)]
    pub in_room: Option<String>,
    /// "the chair near the desk": an object category the target must be
    /// nearest to.
    #[serde(default)]
    pub near: Option<String>,
}

/// The target of "go to the fifth floor": the floor itself.
pub(crate) const FLOOR_TARGET: &str = "floor";

/// Ordinal floor names, by floor index (0 is the ground floor).
const ORDINAL_FLOORS: [&str; 10] = [
    "ground", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
];

/// Words for rooms that the building names otherwise.
const SYNONYMS: &[(&str, &str)] = &[
    ("restroom", "bathroom"),
    ("washroom", "bathroom"),
    ("loo", "bathroom"),
    ("lavatory", "bathroom"),
    ("study", "office"),
    ("lounge", "living room"),
    ("sitting room", "living room"),
    ("family room", "living room"),
    ("bed room", "bedroom"),
    ("sofa", "couch"),
    ("stairs", "stairwell"),
    ("staircase", "stairwell"),
];

fn canonical(name: &str) -> String {
    let n = name.trim();
    SYNONYMS
        .iter()
        .find(|(w, _)| *w == n)
        .map_or(n, |(_, c)| c)
        .to_string()
}

/// Where an errand takes what it fetched.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Deliver {
    /// Back to whoever asked, where they asked ("bring me ...").
    Me,
    /// To a place ("... to the kitchen").
    To(Command),
}

/// A parsed errand: fetch something and take it somewhere.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Errand {
    /// What to fetch: "the book in the bedroom, upstairs".
    pub item: Command,
    /// Where to take it.
    pub deliver: Deliver,
}

/// Parses errands such as "bring me the book from the bedroom upstairs",
/// "fetch a towel" or "take the pillow to the living room".
///
/// The grammar: a verb ("bring", "fetch", "get", "carry", "take"), an
/// optional "me", the item as for [`parse_command`] ("from the bedroom"
/// reads as "in the bedroom"), and an optional destination ("to the
/// kitchen", "to me"). Without a destination the item comes back to
/// whoever asked.
///
/// # Errors
///
/// [`MissionError::Parse`] if the text is not an errand or names no item.
pub fn parse_errand(text: &str) -> Result<Errand, MissionError> {
    let s = format!(
        " {} ",
        text.trim()
            .trim_end_matches(['.', '!', '?'])
            .to_ascii_lowercase()
            .replace("please", " ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    );
    let not = || MissionError::Parse(text.into());
    let rest = ["bring", "fetch", "get", "carry", "take"]
        .iter()
        .find_map(|v| s.strip_prefix(&format!(" {v} ")))
        .ok_or_else(not)?;
    // "take me to ...", "take the lift to ...": going, not fetching.
    if ["me to ", "the lift ", "the elevator "]
        .iter()
        .any(|w| rest.starts_with(w))
    {
        return Err(not());
    }
    let rest = format!(" {}", rest.strip_prefix("me ").unwrap_or(rest));
    let (item, deliver) = if let Some(i) = rest.rfind(" to me ") {
        (format!("{}{}", &rest[..i], &rest[i + 6..]), Deliver::Me)
    } else if let Some(i) = rest.rfind(" to the ") {
        let place = parse_command(&format!("go{}", &rest[i..]))?;
        (rest[..i].to_string(), Deliver::To(place))
    } else {
        (rest, Deliver::Me)
    };
    let item = item
        .replace(" from upstairs", " upstairs")
        .replace(" from downstairs", " downstairs")
        .replace(" from the ", " in the ");
    let item = parse_command(&item).map_err(|_| not())?;
    if item.target == FLOOR_TARGET {
        return Err(not());
    }
    Ok(Errand { item, deliver })
}

/// Splits "go to the kitchen, then the bedroom upstairs" into one command
/// text per step, at "then", "and then", "after that" and semicolons. A
/// step without a verb is a "go to".
#[must_use]
pub fn split_sequence(text: &str) -> Vec<String> {
    let mut s = format!(" {} ", text.to_ascii_lowercase());
    for sep in [
        ", and then ",
        " and then ",
        ", then ",
        " then ",
        " after that ",
        ";",
    ] {
        s = s.replace(sep, " | ");
    }
    s.split('|')
        .map(|p| p.trim().trim_matches(',').trim().to_string())
        .filter(|p| !p.is_empty())
        .collect()
}

/// Parses commands such as "go to the bedroom upstairs", "take me to the
/// desk on the first floor" or "find a toilet downstairs".
///
/// The grammar: an optional verb phrase ("go to", "take me to", "walk to",
/// "find", "head to"), an optional article, the target, and optional floor
/// words ("upstairs", "downstairs", "on the ground / first / second
/// floor", "on floor N"). Case and trailing punctuation are ignored.
///
/// # Errors
///
/// [`MissionError::Parse`] if no target is left.
pub fn parse_command(text: &str) -> Result<Command, MissionError> {
    let mut s = text
        .trim()
        .trim_end_matches(['.', '!', '?'])
        .to_ascii_lowercase();
    s = s.replace("please", " ");
    let mut floor = FloorQualifier::Any;
    // "to the fifth floor", "to floor 5": the floor itself is the goal.
    let mut floor_goal = false;
    for (n, w) in ORDINAL_FLOORS.iter().enumerate() {
        for (prefix, goal) in [("to the ", true), ("on the ", false)] {
            let words = format!("{prefix}{w} floor");
            if s.contains(&words) {
                floor = FloorQualifier::Floor(n);
                floor_goal |= goal;
                s = s.replace(&words, if goal { "to " } else { " " });
            }
        }
    }
    for (words, q) in [
        ("upstairs", FloorQualifier::Up),
        ("downstairs", FloorQualifier::Down),
    ] {
        if s.contains(words) {
            floor = q;
            s = s.replace(words, " ");
        }
    }
    for (prefix, goal) in [("to floor ", true), ("on floor ", false)] {
        if let Some(i) = s.find(prefix) {
            let n: String = s[i + prefix.len()..]
                .chars()
                .take_while(char::is_ascii_digit)
                .collect();
            if let Ok(k) = n.parse() {
                floor = FloorQualifier::Floor(k);
                floor_goal |= goal;
                let keep = if goal { "to " } else { " " };
                s = format!("{}{keep}{}", &s[..i], &s[i + prefix.len() + n.len()..]);
            }
        }
    }
    // "the second ...": an ordinal before the target.
    let mut ordinal = 0;
    for (i, w) in ["first", "second", "third", "fourth", "fifth"]
        .iter()
        .enumerate()
    {
        let pat = format!(" {w} ");
        if format!(" {s} ").contains(&pat) && !s.contains(&format!("{w} floor")) {
            ordinal = i;
            s = format!(" {s} ").replacen(&pat, " ", 1).trim().to_string();
            break;
        }
    }
    // "... in the kitchen", "... near the desk".
    let mut near: Option<String> = None;
    let mut in_room: Option<String> = None;
    for key in [" near the ", " next to the ", " by the ", " in the "] {
        if let Some(i) = s.find(key) {
            let rest = s[i + key.len()..].trim().to_string();
            let slot = if key == " in the " {
                &mut in_room
            } else {
                &mut near
            };
            if !rest.is_empty() && slot.is_none() {
                *slot = Some(canonical(&rest));
                s = s[..i].to_string();
            }
        }
    }
    let mut words: Vec<&str> = s.split_whitespace().collect();
    for verb in [
        &["take", "the", "lift", "to"][..],
        &["take", "the", "elevator", "to"],
        &["take", "me", "to"],
        &["go", "to"],
        &["walk", "to"],
        &["head", "to"],
        &["go", "into"],
        &["find"],
        &["go"],
    ] {
        if words.len() >= verb.len() && words[..verb.len()] == *verb {
            words.drain(..verb.len());
            break;
        }
    }
    if matches!(words.first(), Some(&("the" | "a" | "an"))) {
        words.remove(0);
    }
    let mut target = canonical(&words.join(" "));
    if target.is_empty() && floor_goal {
        target = FLOOR_TARGET.into();
    }
    if target.is_empty() {
        return Err(MissionError::Parse(text.into()));
    }
    Ok(Command {
        target,
        floor,
        ordinal,
        in_room,
        near,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_targets_and_floor_words() {
        let c = parse_command("Go to the bedroom upstairs.").unwrap();
        assert_eq!(c.target, "bedroom");
        assert_eq!(c.floor, FloorQualifier::Up);
        let c = parse_command("please take me to the living room on the ground floor").unwrap();
        assert_eq!(c.target, "living room");
        assert_eq!(c.floor, FloorQualifier::Floor(0));
        let c = parse_command("find a toilet on floor 1").unwrap();
        assert_eq!(c.target, "toilet");
        assert_eq!(c.floor, FloorQualifier::Floor(1));
        assert!(parse_command("go upstairs").is_err());
    }

    #[test]
    fn ordinals_places_synonyms_and_sequences() {
        let c = parse_command("go to the second bedroom upstairs").unwrap();
        assert_eq!(
            (c.target.as_str(), c.ordinal, c.floor),
            ("bedroom", 1, FloorQualifier::Up)
        );
        let c = parse_command("take me to the table in the kitchen").unwrap();
        assert_eq!(c.target, "table");
        assert_eq!(c.in_room.as_deref(), Some("kitchen"));
        let c = parse_command("go to the chair near the desk on the first floor").unwrap();
        assert_eq!(c.near.as_deref(), Some("desk"));
        assert_eq!(c.floor, FloorQualifier::Floor(1));
        assert_eq!(
            parse_command("find the restroom").unwrap().target,
            "bathroom"
        );
        assert_eq!(parse_command("go to the study").unwrap().target, "office");
        let steps = split_sequence("Go to the kitchen, then the bedroom upstairs and then the loo");
        assert_eq!(
            steps,
            vec!["go to the kitchen", "the bedroom upstairs", "the loo"]
        );
        assert_eq!(parse_command(&steps[1]).unwrap().target, "bedroom");
        let c = parse_command("take the lift to the fifth floor").unwrap();
        assert_eq!(
            (c.target.as_str(), c.floor),
            (FLOOR_TARGET, FloorQualifier::Floor(5))
        );
        let e = parse_errand("Bring me the book from the bedroom upstairs!").unwrap();
        assert_eq!(
            (
                e.item.target.as_str(),
                e.item.in_room.as_deref(),
                e.item.floor
            ),
            ("book", Some("bedroom"), FloorQualifier::Up)
        );
        assert_eq!(e.deliver, Deliver::Me);
        let e = parse_errand("take the pillow to the living room downstairs").unwrap();
        assert_eq!(e.item.target, "pillow");
        assert_eq!(e.item.floor, FloorQualifier::Any);
        let Deliver::To(place) = e.deliver else {
            panic!("a place")
        };
        assert_eq!(
            (place.target.as_str(), place.floor),
            ("living room", FloorQualifier::Down)
        );
        assert_eq!(
            parse_errand("fetch a towel to me").unwrap().item.target,
            "towel"
        );
        assert_eq!(
            parse_errand("bring me a plush toy from upstairs")
                .unwrap()
                .item,
            parse_command("a plush toy upstairs").unwrap()
        );
        assert!(parse_errand("go to the kitchen").is_err());
        assert!(parse_errand("take me to the kitchen").is_err());
        assert!(parse_errand("take the lift to the fifth floor").is_err());
        let c = parse_command("go to floor 3").unwrap();
        assert_eq!(
            (c.target.as_str(), c.floor),
            (FLOOR_TARGET, FloorQualifier::Floor(3))
        );
    }
}
