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
    for (words, q) in [
        ("upstairs", FloorQualifier::Up),
        ("downstairs", FloorQualifier::Down),
        ("on the ground floor", FloorQualifier::Floor(0)),
        ("on the first floor", FloorQualifier::Floor(1)),
        ("on the second floor", FloorQualifier::Floor(2)),
        ("on the third floor", FloorQualifier::Floor(3)),
    ] {
        if s.contains(words) {
            floor = q;
            s = s.replace(words, " ");
        }
    }
    if let Some(i) = s.find("on floor ") {
        let n: String = s[i + 9..]
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        if let Ok(n) = n.parse() {
            floor = FloorQualifier::Floor(n);
            s = format!("{} {}", &s[..i], &s[i + 9 + n.to_string().len()..]);
        }
    }
    let mut words: Vec<&str> = s.split_whitespace().collect();
    for verb in [
        &["take", "me", "to"][..],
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
    let target = words.join(" ");
    if target.is_empty() {
        return Err(MissionError::Parse(text.into()));
    }
    Ok(Command { target, floor })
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
}
