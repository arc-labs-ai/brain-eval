use super::*;

fn endpoint(base: &str, key: &str) -> Endpoint {
    Endpoint::new(
        ProviderBaseUrl::parse(base, Provider::Proxy).expect("base url"),
        key.parse().expect("key env"),
    )
}

#[test]
fn gpt6_ids_speak_openai_and_claude_ids_speak_anthropic() {
    for id in ["gpt-6-mini", "gpt-6.1", "gpt-6.1.2-mini", "gpt-6-mini-2026"] {
        let model = ModelId::parse(id, Role::Judge).expect(id);
        assert_eq!(model.dialect(), Dialect::OpenAi, "{id}");
        assert_eq!(model.as_str(), id);
    }
    for id in ["claude-sonnet-5-5", "claude-haiku-5-5", "Claude-opus-5"] {
        let model = ModelId::parse(id, Role::Synth).expect(id);
        assert_eq!(model.dialect(), Dialect::Anthropic, "{id}");
    }
}

#[test]
fn a_model_outside_the_policy_is_refused_against_its_role_setting() {
    for id in [
        "",
        "gpt-5-mini",
        "gpt-6",
        "gpt-6-",
        "gpt-6.",
        "gpt-6..1",
        "gpt-6.x",
        "gpt-6.1-",
        "gpt-6-mini--x",
        "claude-",
        "claude-sonnet_5",
        "llama-3",
    ] {
        let judge = ModelId::parse(id, Role::Judge).expect_err(id);
        assert_eq!(judge, ScoringError::Model { role: Role::Judge }, "{id:?}");
        assert_eq!(judge.setting(), "scoring.judge");
        let synth = ModelId::parse(id, Role::Synth).expect_err(id);
        assert_eq!(synth.setting(), "scoring.synth");
    }
}

#[test]
fn each_dialect_has_its_canonical_base_and_provider_slot() {
    assert_eq!(Dialect::OpenAi.kind(), "openai");
    assert_eq!(Dialect::Anthropic.kind(), "anthropic");
    assert_eq!(Dialect::OpenAi.provider(), Provider::OpenAi);
    assert_eq!(Dialect::Anthropic.provider(), Provider::Anthropic);
    for dialect in [Dialect::OpenAi, Dialect::Anthropic] {
        ProviderBaseUrl::parse(dialect.base_url(), dialect.provider()).expect("canonical base");
    }
}

#[test]
fn a_provider_base_is_an_http_api_root() {
    for base in [
        "https://api.openai.com/v1",
        "https://api.anthropic.com/v1/",
        "http://127.0.0.1:4000",
        "http://localhost:4000/v1",
        "http://[::1]:4000/openai/v1",
        "https://proxy.internal:8080/openai/v1",
    ] {
        let url = ProviderBaseUrl::parse(base, Provider::Proxy).expect(base);
        assert!(
            url.as_str().starts_with(base.trim_end_matches('/')),
            "{base}"
        );
    }
}

#[test]
fn a_provider_base_refuses_credentials_query_fragment_port_zero_and_operation_paths() {
    for base in [
        "",
        "api.openai.com/v1",
        "ftp://api.openai.com",
        "https://",
        "https://user:pw@api.openai.com/v1",
        "https://api.openai.com/v1?key=1",
        "https://api.openai.com/v1#x",
        "https://api.openai.com:0/v1",
        "https://api.openai.com/v1/chat/completions",
        "https://api.openai.com/v1/chat/completions/",
        "https://api.anthropic.com/v1/messages",
        "https://api.openai.com/ v1",
        "https://api.openai.com\\v1",
        "https://api.openai.com/v1\u{7}",
    ] {
        for provider in [Provider::Proxy, Provider::OpenAi, Provider::Anthropic] {
            let error = ProviderBaseUrl::parse(base, provider).expect_err(base);
            assert_eq!(error, ScoringError::BaseUrl { provider }, "{base:?}");
            assert_eq!(error.setting(), provider.base_setting());
        }
    }
}

/// The provider key is sent with every request, so plain HTTP is allowed
/// only where it never leaves the machine.
#[test]
fn a_provider_base_refuses_plain_http_to_a_host_off_the_machine() {
    for base in [
        "http://proxy.internal:8080/openai/v1",
        "http://api.openai.com/v1",
        "http://10.0.0.5:4000",
        "http://[2001:db8::1]:4000",
        "http://localhost.example.com/v1",
    ] {
        for provider in [Provider::Proxy, Provider::OpenAi, Provider::Anthropic] {
            let error = ProviderBaseUrl::parse(base, provider).expect_err(base);
            assert_eq!(error, ScoringError::BaseUrl { provider }, "{base:?}");
            assert_eq!(error.setting(), provider.base_setting());
        }
    }
}

#[test]
fn provider_slots_name_their_settings() {
    for (name, provider) in [
        ("proxy", Provider::Proxy),
        ("openai", Provider::OpenAi),
        ("anthropic", Provider::Anthropic),
    ] {
        assert_eq!(name.parse(), Ok(provider));
        assert_eq!(provider.to_string(), name);
        assert_eq!(
            provider.base_setting(),
            format!("providers.{name}.base_url")
        );
        assert_eq!(provider.key_setting(), format!("providers.{name}.key_env"));
    }
}

#[test]
fn an_unknown_provider_name_is_refused_against_providers() {
    for name in ["", "Proxy", "azure", "open_ai"] {
        let error = name.parse::<Provider>().expect_err(name);
        assert_eq!(error, ScoringError::ProviderName);
        assert_eq!(error.setting(), "providers");
    }
}

#[test]
fn a_provider_slot_is_configured_at_most_once() {
    let set = ProviderSet::default()
        .with(
            Provider::OpenAi,
            endpoint("https://api.openai.com/v1", "OPENAI_API_KEY"),
        )
        .expect("first openai");
    let error = set
        .with(
            Provider::OpenAi,
            endpoint("https://other.example/v1", "OTHER_KEY"),
        )
        .expect_err("second openai");
    assert_eq!(
        error,
        ScoringError::DuplicateProvider {
            provider: Provider::OpenAi
        }
    );
    assert_eq!(error.setting(), "providers.openai.base_url");
}

#[test]
fn a_model_calls_its_dialect_slot_before_the_proxy() {
    let openai = endpoint("https://api.openai.com/v1", "OPENAI_API_KEY");
    let proxy = endpoint("http://127.0.0.1:4000", "PROXY_KEY");
    let set = ProviderSet::default()
        .with(Provider::OpenAi, openai.clone())
        .and_then(|set| set.with(Provider::Proxy, proxy.clone()))
        .expect("two slots");
    let gpt = ModelId::parse("gpt-6-mini", Role::Judge).expect("gpt");
    let claude = ModelId::parse("claude-sonnet-5-5", Role::Synth).expect("claude");
    assert_eq!(set.for_model(&gpt), Some(&openai));
    assert_eq!(set.for_model(&claude), Some(&proxy));
    assert_eq!(set.get(Provider::Anthropic), None);
    assert_eq!(ProviderSet::default().for_model(&gpt), None);
}
