//! A scan's annotated objects.

use glam::DVec3;
use robot_navigation::Permanence;
use serde::{Deserialize, Serialize};

use crate::MissionError;

/// One annotated object: what it is, which region (room) it belongs to,
/// and its bounding box.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CatalogObject {
    /// The scan's object id.
    pub id: u64,
    /// Category, e.g. "bed".
    pub category: String,
    /// The scan's region (room) id.
    pub region: i64,
    /// Box corner, minimum (m).
    pub min: DVec3,
    /// Box corner, maximum (m).
    pub max: DVec3,
}

impl CatalogObject {
    /// Whether it is part of the building, furniture, or moves on its own.
    #[must_use]
    pub fn permanence(&self) -> Permanence {
        Permanence::of_category(&self.category)
    }

    /// Centre of the box (m).
    #[must_use]
    pub fn centre(&self) -> DVec3 {
        0.5 * (self.min + self.max)
    }
}

/// Every annotated object of a scan.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Catalog {
    /// The objects.
    pub objects: Vec<CatalogObject>,
}

impl Catalog {
    /// Reads the `"catalog"` list of a JSON file written by
    /// `hm3d_semantics.py` (or a bare `{"objects": [...]}` catalog).
    ///
    /// # Errors
    ///
    /// [`MissionError::Invalid`] if the JSON does not hold a catalog.
    pub fn from_json(text: &str) -> Result<Self, MissionError> {
        #[derive(Deserialize)]
        struct File {
            catalog: Vec<CatalogObject>,
        }
        if let Ok(f) = serde_json::from_str::<File>(text) {
            return Ok(Self { objects: f.catalog });
        }
        serde_json::from_str(text).map_err(|e| MissionError::Invalid(e.to_string()))
    }

    /// The objects of a category (case-insensitive).
    pub fn of_category<'a>(&'a self, category: &'a str) -> impl Iterator<Item = &'a CatalogObject> {
        self.objects
            .iter()
            .filter(move |o| o.category.eq_ignore_ascii_case(category))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_semantics_script_output() {
        let text = r#"{"objects": [], "catalog": [
            {"id": 3, "category": "toilet", "region": 0, "permanence": "static",
             "min": [1.0, 2.0, 0.0], "max": [1.5, 2.5, 0.5]}]}"#;
        let c = Catalog::from_json(text).unwrap();
        assert_eq!(c.objects.len(), 1);
        assert_eq!(c.of_category("Toilet").count(), 1);
        assert_eq!(c.objects[0].permanence(), Permanence::Static);
    }
}
