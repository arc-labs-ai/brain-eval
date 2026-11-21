//! OpenAI chat-completions API: the request body this client sends and the
//! reply shape it reads back.

use serde::Deserialize;

use super::usage::{cost_of, salvage, AttemptCost, TokenUsage};
use super::{http_err, net_err, parse_err, CallError, LlmClient};

const OPENAI_URL: &str = "https://api.openai.com/v1/chat/completions";

impl LlmClient {
    pub(super) async fn call_openai(
        &self,
        prompt: &str,
        max_tokens: u32,
        json_mode: bool,
    ) -> Result<(String, AttemptCost), CallError> {
        let mut body = serde_json::json!({
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": 0,
            "messages": [{ "role": "user", "content": prompt }],
        });
        if json_mode {
            // Constrain the reply to a syntactically valid JSON object so the
            // grader never has to salvage a verdict from prose.
            body["response_format"] = serde_json::json!({ "type": "json_object" });
        }
        let resp = self
            .client
            .post(OPENAI_URL)
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await
            .map_err(net_err)?;
        let status = resp.status();
        let text = resp.text().await.map_err(net_err)?;
        if !status.is_success() {
            return Err(http_err("openai", status, &text));
        }
        parse_openai_body(&text)
    }
}

/// Parse an OpenAI `/v1/chat/completions` success body into reply text + cost.
pub(super) fn parse_openai_body(body: &str) -> Result<(String, AttemptCost), CallError> {
    #[derive(Deserialize)]
    struct Resp {
        choices: Vec<Choice>,
        /// Raw `Value` for the same reason as the Anthropic shape above.
        #[serde(default)]
        usage: Option<serde_json::Value>,
    }
    #[derive(Deserialize)]
    struct Choice {
        message: Message,
    }
    #[derive(Deserialize)]
    struct Message {
        #[serde(default)]
        content: String,
    }
    let parsed: Resp =
        serde_json::from_str(body).map_err(|e| parse_err(e, salvage(body, openai_usage)))?;
    let cost = cost_of(parsed.usage.as_ref().and_then(openai_usage));
    Ok((
        parsed
            .choices
            .into_iter()
            .next()
            .map(|c| c.message.content)
            .unwrap_or_default(),
        cost,
    ))
}
/// OpenAI chat completions: `usage: {prompt_tokens, completion_tokens,
/// total_tokens}`.
fn openai_usage(usage: &serde_json::Value) -> Option<TokenUsage> {
    Some(TokenUsage {
        input_tokens: usage.get("prompt_tokens")?.as_u64()?,
        output_tokens: usage.get("completion_tokens")?.as_u64()?,
    })
}

#[cfg(test)]
mod tests {
    use super::super::usage::{AttemptCost, TokenUsage};
    use super::parse_openai_body;

    /// A real OpenAI `/v1/chat/completions` 200 body, same treatment.
    const OPENAI_BODY: &str = r#"{
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Berlin"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 19, "completion_tokens": 7, "total_tokens": 26}
    }"#;
    #[test]
    fn openai_usage_comes_off_prompt_and_completion_tokens() {
        let (text, cost) = parse_openai_body(OPENAI_BODY).expect("parses");
        assert_eq!(text, "Berlin");
        // `total_tokens` (26) is the sum and is deliberately not stored.
        assert_eq!(
            cost,
            AttemptCost::Reported(TokenUsage {
                input_tokens: 19,
                output_tokens: 7,
            })
        );
    }
}
