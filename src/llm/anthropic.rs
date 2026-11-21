//! Anthropic Messages API: the request body this client sends and the reply
//! shape it reads back.

use serde::Deserialize;

use super::usage::{cost_of, salvage, AttemptCost, TokenUsage};
use super::{http_err, net_err, parse_err, CallError, LlmClient};

/// Tool name used to force structured output on Anthropic.
const JSON_TOOL: &str = "emit_json";
const ANTHROPIC_URL: &str = "https://api.anthropic.com/v1/messages";

impl LlmClient {
    pub(super) async fn call_anthropic(
        &self,
        prompt: &str,
        max_tokens: u32,
        json_mode: Option<&serde_json::Value>,
    ) -> Result<(String, AttemptCost), CallError> {
        let mut body = serde_json::json!({
            "model": self.model,
            "max_tokens": max_tokens,
            // Deterministic grading/synthesis for reproducible eval numbers.
            "temperature": 0,
            "messages": [{ "role": "user", "content": prompt }],
        });
        if let Some(schema) = json_mode {
            // `json_mode` used to be accepted here and dropped on the floor
            // while `call_openai` honoured it, so the SAME judge prompt was
            // schema-constrained on one provider and free text on the other.
            // Measured consequence on a real run: the model answered in a
            // ```json fence with a long `reasoning` string, the reply hit
            // `max_tokens` mid-string so it carried no closing brace, the
            // brace-span parser found nothing to parse, and the grade
            // silently degraded to the heuristic judge. A run can lose most
            // of its LLM grading that way and still print a number.
            //
            // A forced tool call is Anthropic's structured-output mechanism:
            // the model fills the schema instead of writing prose about it.
            body["tools"] = serde_json::json!([{
                "name": JSON_TOOL,
                "description": "Return the answer as arguments to this tool.",
                // Deliberately permissive: callers here parse the object
                // themselves and each judge wants different keys, so pinning
                // a shape would reject valid replies.
                "input_schema": schema,
            }]);
            body["tool_choice"] = serde_json::json!({ "type": "tool", "name": JSON_TOOL });
        }
        let resp = self
            .client
            .post(ANTHROPIC_URL)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&body)
            .send()
            .await
            .map_err(net_err)?;
        let status = resp.status();
        let text = resp.text().await.map_err(net_err)?;
        if !status.is_success() {
            return Err(http_err("anthropic", status, &text));
        }
        parse_anthropic_body(&text)
    }
}

/// Parse an Anthropic `/v1/messages` success body into reply text + cost.
pub(super) fn parse_anthropic_body(body: &str) -> Result<(String, AttemptCost), CallError> {
    #[derive(Deserialize)]
    struct Resp {
        content: Vec<Block>,
        /// Read as a raw `Value`, not a typed struct, on purpose: a `usage`
        /// block that changes shape must cost us the cost figure only, not
        /// the reply. Typed here, one renamed field would turn every graded
        /// answer into a parse error.
        #[serde(default)]
        usage: Option<serde_json::Value>,
    }
    #[derive(Deserialize)]
    struct Block {
        #[serde(rename = "type", default)]
        kind: String,
        #[serde(default)]
        text: String,
        /// Arguments of a `tool_use` block — present when `json_mode`
        /// forced the tool. Anthropic validated these before sending,
        /// so they are a JSON value, not a string that might not be one.
        #[serde(default)]
        input: Option<serde_json::Value>,
    }
    let parsed: Resp =
        serde_json::from_str(body).map_err(|e| parse_err(e, salvage(body, anthropic_usage)))?;
    let cost = cost_of(parsed.usage.as_ref().and_then(anthropic_usage));
    // Tool arguments win: when the tool was forced, any text block beside
    // it is commentary, and taking that instead is what handed the parser
    // a fence to choke on.
    if let Some(args) = parsed
        .content
        .iter()
        .find(|b| b.kind == "tool_use")
        .and_then(|b| b.input.as_ref())
    {
        return Ok((args.to_string(), cost));
    }
    Ok((parsed.content.into_iter().map(|b| b.text).collect(), cost))
}
/// Anthropic Messages: `usage: {input_tokens, output_tokens, …}`.
fn anthropic_usage(usage: &serde_json::Value) -> Option<TokenUsage> {
    Some(TokenUsage {
        input_tokens: usage.get("input_tokens")?.as_u64()?,
        output_tokens: usage.get("output_tokens")?.as_u64()?,
    })
}

#[cfg(test)]
mod tests {
    use super::super::usage::{AttemptCost, TokenUsage};
    use super::parse_anthropic_body;

    /// A real Anthropic `/v1/messages` 200 body, trimmed to the fields this
    /// client reads plus the `usage` block as the API sends it.
    const ANTHROPIC_BODY: &str = r#"{
        "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-5-haiku-20241022",
        "content": [{"type": "text", "text": "Berlin"}],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": {"input_tokens": 2095, "output_tokens": 503}
    }"#;
    #[test]
    fn anthropic_usage_comes_off_input_and_output_tokens() {
        let (text, cost) = parse_anthropic_body(ANTHROPIC_BODY).expect("parses");
        assert_eq!(text, "Berlin");
        assert_eq!(
            cost,
            AttemptCost::Reported(TokenUsage {
                input_tokens: 2095,
                output_tokens: 503,
            })
        );
    }
}
