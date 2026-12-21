// Modified by Delta-AI under Apache 2.0
//! Usage tracking types for OpenAI-compatible API.
//!
//! This module provides types for token usage reporting in OpenAI-compatible responses,
//! including prompt tokens, completion tokens, and total token counts.
//!
//! Field naming follows OpenAI conventions:
//! - Standard OpenAI fields (e.g. `prompt_tokens`) keep their original names.
//! - `prompt_tokens_details.cached_tokens` is the OpenAI-standard field for cache reads.
//! - Non-standard TensorZero fields use a `tensorzero_` prefix (e.g. `tensorzero_cost`,
//!   `tensorzero_currency`, `tensorzero_costs`, `tensorzero_provider_cache_write_input_tokens`).

use std::collections::BTreeMap;

use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use serde::Serialize;
use tensorzero_types::Currency;

use crate::inference::types::Usage;

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct OpenAICompatiblePromptTokensDetails {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct OpenAICompatibleUsage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<OpenAICompatiblePromptTokensDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensorzero_provider_cache_write_input_tokens: Option<u32>,
    #[serde(with = "rust_decimal::serde::float_option")]
    pub tensorzero_cost: Option<Decimal>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensorzero_currency: Option<Currency>,
    /// Per-currency totals keyed by ISO 4217 code, filled from a `Usage` that
    /// carries a figure. A `Usage` already summed across currencies carries none
    /// and leaves the map empty; `sum_usage_strict` keeps the split where priced
    /// calls are summed one by one.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub tensorzero_costs: BTreeMap<String, f64>,
}

impl OpenAICompatibleUsage {
    pub fn zero() -> Self {
        Self {
            prompt_tokens: Some(0),
            completion_tokens: Some(0),
            total_tokens: Some(0),
            prompt_tokens_details: None,
            tensorzero_provider_cache_write_input_tokens: None,
            tensorzero_cost: Some(Decimal::ZERO),
            tensorzero_currency: None,
            tensorzero_costs: BTreeMap::new(),
        }
    }

    fn cached_tokens(&self) -> Option<u32> {
        self.prompt_tokens_details.and_then(|d| d.cached_tokens)
    }

    /// Sum `OpenAICompatibleUsage` and `Usage` instances.
    ///
    /// `None` contaminates for core fields (`prompt_tokens`, `completion_tokens`,
    /// `total_tokens`, `tensorzero_cost`). Cache fields use lenient semantics:
    /// `None` means not-reported and preserves the known value.
    pub fn sum_usage_strict(&mut self, other: &Usage) {
        self.prompt_tokens = match (self.prompt_tokens, other.input_tokens) {
            (Some(a), Some(b)) => Some(a + b),
            _ => None,
        };

        self.completion_tokens = match (self.completion_tokens, other.output_tokens) {
            (Some(a), Some(b)) => Some(a + b),
            _ => None,
        };

        self.total_tokens = match (self.total_tokens, other.total_tokens()) {
            (Some(a), Some(b)) => Some(a + b),
            _ => None,
        };

        // For cache tokens, None means "not reported by provider" — preserve
        // the known value rather than dropping the entire aggregate.
        let new_cached_tokens = match (self.cached_tokens(), other.provider_cache_read_input_tokens)
        {
            (Some(a), Some(b)) => Some(a + b),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        self.prompt_tokens_details =
            new_cached_tokens.map(|ct| OpenAICompatiblePromptTokensDetails {
                cached_tokens: Some(ct),
            });

        self.tensorzero_provider_cache_write_input_tokens = match (
            self.tensorzero_provider_cache_write_input_tokens,
            other.provider_cache_write_input_tokens,
        ) {
            (Some(a), Some(b)) => Some(a + b),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };

        self.tensorzero_cost = match (self.tensorzero_cost, other.cost) {
            (Some(a), Some(b)) => {
                match merge_usage_currency(self.tensorzero_currency, other.currency) {
                    Some(currency) => {
                        self.tensorzero_currency = Some(currency);
                        Some(a + b)
                    }
                    None => {
                        self.tensorzero_currency = None;
                        None
                    }
                }
            }
            _ => {
                self.tensorzero_currency = None;
                None
            }
        };
        add_usage_cost(&mut self.tensorzero_costs, other);
    }
}

fn add_usage_cost(map: &mut BTreeMap<String, f64>, usage: &Usage) {
    let Some(cost) = usage.cost else {
        return;
    };
    // Skip the `Usage::zero()` / accumulator sentinel (`cost = 0`, no currency).
    if cost.is_zero() && usage.currency.is_none() {
        return;
    }
    let Some(amount) = cost.to_f64() else {
        return;
    };
    let code = usage.currency.unwrap_or(Currency::USD).as_str().to_string();
    *map.entry(code).or_insert(0.0) += amount;
}

fn merge_usage_currency(left: Option<Currency>, right: Option<Currency>) -> Option<Currency> {
    match (left, right) {
        (None, None) => Some(Currency::USD),
        (Some(value), None) | (None, Some(value)) => Some(value),
        (Some(left), Some(right)) if left == right => Some(left),
        (Some(_), Some(_)) => None,
    }
}

impl From<Usage> for OpenAICompatibleUsage {
    fn from(usage: Usage) -> Self {
        let mut tensorzero_costs = BTreeMap::new();
        add_usage_cost(&mut tensorzero_costs, &usage);
        OpenAICompatibleUsage {
            prompt_tokens: usage.input_tokens,
            completion_tokens: usage.output_tokens,
            total_tokens: usage.total_tokens(),
            prompt_tokens_details: usage.provider_cache_read_input_tokens.map(|ct| {
                OpenAICompatiblePromptTokensDetails {
                    cached_tokens: Some(ct),
                }
            }),
            tensorzero_provider_cache_write_input_tokens: usage.provider_cache_write_input_tokens,
            tensorzero_cost: usage.cost,
            tensorzero_currency: usage.currency,
            tensorzero_costs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn test_sum_usage_strict_both_some() {
        let mut usage = OpenAICompatibleUsage::zero();
        let other = Usage {
            input_tokens: Some(10),
            output_tokens: Some(20),
            provider_cache_read_input_tokens: Some(5),
            provider_cache_write_input_tokens: Some(3),
            cost: Some(Decimal::new(1, 2)),
            currency: None,
        };
        usage.sum_usage_strict(&other);
        expect_that!(usage.prompt_tokens, some(eq(10)));
        expect_that!(usage.completion_tokens, some(eq(20)));
        expect_that!(usage.total_tokens, some(eq(30)));
        expect_that!(usage.cached_tokens(), some(eq(5)));
        expect_that!(
            usage.tensorzero_provider_cache_write_input_tokens,
            some(eq(3))
        );
    }

    #[gtest]
    fn test_sum_usage_strict_cache_none_preserves_known_value() {
        // Start with known cache values, sum with None cache — should preserve existing
        let mut usage = OpenAICompatibleUsage {
            prompt_tokens: Some(100),
            completion_tokens: Some(50),
            total_tokens: Some(150),
            prompt_tokens_details: Some(OpenAICompatiblePromptTokensDetails {
                cached_tokens: Some(80),
            }),
            tensorzero_provider_cache_write_input_tokens: Some(20),
            tensorzero_cost: Some(Decimal::new(5, 2)),
            tensorzero_currency: None,
            tensorzero_costs: BTreeMap::new(),
        };
        let other = Usage {
            input_tokens: Some(10),
            output_tokens: Some(5),
            provider_cache_read_input_tokens: None,
            provider_cache_write_input_tokens: None,
            cost: Some(Decimal::new(1, 2)),
            currency: None,
        };
        usage.sum_usage_strict(&other);
        expect_that!(usage.prompt_tokens, some(eq(110)));
        expect_that!(
            usage.cached_tokens(),
            some(eq(80)),
            "None cache should preserve the existing value, not contaminate to None"
        );
        expect_that!(
            usage.tensorzero_provider_cache_write_input_tokens,
            some(eq(20)),
            "None cache should preserve the existing value, not contaminate to None"
        );
    }

    #[gtest]
    fn test_sum_usage_strict_cache_none_from_accumulator_preserves_other() {
        // Start with None cache, sum with Some — should pick up the value
        let mut usage = OpenAICompatibleUsage {
            prompt_tokens: Some(0),
            completion_tokens: Some(0),
            total_tokens: Some(0),
            prompt_tokens_details: None,
            tensorzero_provider_cache_write_input_tokens: None,
            tensorzero_cost: Some(Decimal::ZERO),
            tensorzero_currency: None,
            tensorzero_costs: BTreeMap::new(),
        };
        let other = Usage {
            input_tokens: Some(10),
            output_tokens: Some(5),
            provider_cache_read_input_tokens: Some(8),
            provider_cache_write_input_tokens: Some(2),
            cost: Some(Decimal::new(1, 2)),
            currency: None,
        };
        usage.sum_usage_strict(&other);
        expect_that!(
            usage.cached_tokens(),
            some(eq(8)),
            "Should pick up cache value from other when accumulator is None"
        );
        expect_that!(
            usage.tensorzero_provider_cache_write_input_tokens,
            some(eq(2)),
            "Should pick up cache value from other when accumulator is None"
        );
    }

    #[gtest]
    fn test_sum_usage_strict_both_none_cache_stays_none() {
        let mut usage = OpenAICompatibleUsage::default();
        let other = Usage {
            input_tokens: Some(10),
            output_tokens: Some(5),
            provider_cache_read_input_tokens: None,
            provider_cache_write_input_tokens: None,
            cost: None,
            currency: None,
        };
        usage.sum_usage_strict(&other);
        expect_that!(usage.cached_tokens(), none());
        expect_that!(usage.tensorzero_provider_cache_write_input_tokens, none());
    }

    #[gtest]
    fn test_from_usage_preserves_cache_tokens() {
        let usage = Usage {
            input_tokens: Some(100),
            output_tokens: Some(50),
            provider_cache_read_input_tokens: Some(80),
            provider_cache_write_input_tokens: Some(20),
            cost: Some(Decimal::new(5, 2)),
            currency: None,
        };
        let compat: OpenAICompatibleUsage = usage.into();
        expect_that!(compat.prompt_tokens, some(eq(100)));
        expect_that!(compat.completion_tokens, some(eq(50)));
        expect_that!(compat.total_tokens, some(eq(150)));
        expect_that!(compat.cached_tokens(), some(eq(80)));
        expect_that!(
            compat.tensorzero_provider_cache_write_input_tokens,
            some(eq(20))
        );
        expect_that!(compat.tensorzero_cost, some(eq(Decimal::new(5, 2))));
    }

    #[gtest]
    fn test_sum_usage_strict_input_tokens_none_contaminates() {
        // For non-cache fields, None should contaminate (strict behavior)
        let mut usage = OpenAICompatibleUsage::zero();
        let other = Usage {
            input_tokens: None,
            output_tokens: Some(5),
            provider_cache_read_input_tokens: None,
            provider_cache_write_input_tokens: None,
            cost: None,
            currency: None,
        };
        usage.sum_usage_strict(&other);
        expect_that!(
            usage.prompt_tokens,
            none(),
            "None input_tokens should contaminate to None"
        );
        expect_that!(usage.completion_tokens, some(eq(5)));
    }

    #[gtest]
    fn test_sum_usage_strict_mixed_currency_records_split_costs() {
        let mut usage = OpenAICompatibleUsage::from(Usage {
            input_tokens: Some(1),
            output_tokens: Some(1),
            provider_cache_read_input_tokens: None,
            provider_cache_write_input_tokens: None,
            cost: Some(Decimal::ONE),
            currency: Some(Currency::USD),
        });
        usage.sum_usage_strict(&Usage {
            input_tokens: Some(1),
            output_tokens: Some(1),
            provider_cache_read_input_tokens: None,
            provider_cache_write_input_tokens: None,
            cost: Some(Decimal::new(2, 0)),
            currency: Some(Currency::CNY),
        });
        expect_that!(usage.tensorzero_cost, none());
        expect_that!(usage.tensorzero_currency, none());
        expect_that!(usage.tensorzero_costs.get("USD").copied(), some(eq(1.0)));
        expect_that!(usage.tensorzero_costs.get("CNY").copied(), some(eq(2.0)));
    }
}
