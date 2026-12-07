// Modified by Delta-AI under Apache 2.0
use serde::{Deserialize, Serialize};
use tensorzero_types::cost::ImagePricing;

/// Schema revision for `tensorzero.model_aliases_configs`.
pub const STORED_MODEL_ALIAS_CONFIG_SCHEMA_REVISION: i32 = 1;

#[serde_with::skip_serializing_none]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StoredModelAliasTarget {
    pub provider: String,
    pub model: String,
}

#[serde_with::skip_serializing_none]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StoredModelAlias {
    pub task: Option<String>,
    pub targets: Vec<StoredModelAliasTarget>,
    pub min_tokens_per_sec: Option<f64>,
    pub image_pricing: Option<ImagePricing>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn roundtrip_with_task() {
        let alias = StoredModelAlias {
            task: Some("chat".into()),
            targets: vec![StoredModelAliasTarget {
                provider: "openai".into(),
                model: "gpt-4o-mini".into(),
            }],
            min_tokens_per_sec: None,
            image_pricing: None,
        };
        let json = serde_json::to_string(&alias).expect("serialize");
        let back: StoredModelAlias = serde_json::from_str(&json).expect("deserialize");
        expect_that!(back.task.as_deref(), eq(Some("chat")));
    }

    #[gtest]
    fn roundtrip_wildcard_task() {
        let alias = StoredModelAlias {
            task: None,
            targets: vec![],
            min_tokens_per_sec: None,
            image_pricing: None,
        };
        let json = serde_json::to_string(&alias).expect("serialize");
        let back: StoredModelAlias = serde_json::from_str(&json).expect("deserialize");
        expect_that!(back.task.is_none(), eq(true));
    }
}
