use super::*;
use crate::domain::{
    Answerability, IngestScope, Limit, ManifestPath, Namespace, ProviderBaseUrl, Provisioning,
    RepeatScope, Selection, Tolerance, TurnCap, Window,
};

fn gpt() -> ModelId {
    ModelId::parse("gpt-6-mini", Role::Judge).expect("gpt model")
}

fn claude() -> ModelId {
    ModelId::parse("claude-sonnet-5-5", Role::Synth).expect("claude model")
}

fn endpoint(provider: Provider, key: &str) -> Endpoint {
    let base = match provider {
        Provider::Proxy => "http://127.0.0.1:4000",
        Provider::OpenAi => Dialect::OpenAi.base_url(),
        Provider::Anthropic => Dialect::Anthropic.base_url(),
    };
    Endpoint::new(
        ProviderBaseUrl::parse(base, provider).expect("base url"),
        key.parse().expect("key env"),
    )
}

fn providers(slots: &[Provider]) -> ProviderSet {
    slots.iter().fold(ProviderSet::default(), |set, &provider| {
        set.with(provider, endpoint(provider, "KEY"))
            .expect("distinct slots")
    })
}

fn selection(conversation: Option<&str>) -> Selection {
    Selection::new(
        conversation.map(|id| id.parse().expect("conversation id")),
        None,
        None,
        Window::new(0, Limit::All),
        Answerability::Any,
    )
}

fn fresh(record: Option<&str>) -> RunTarget {
    RunTarget::fresh(
        Provisioning::Service,
        record.map(|path| path.parse::<ManifestPath>().expect("manifest")),
        IngestScope::new(TurnCap::All),
        &selection(None),
    )
    .expect("fresh target")
}

#[test]
fn an_explicit_model_without_an_endpoint_is_refused_against_its_key_setting() {
    let error = Scorers::resolve(
        ModelChoice::Explicit(gpt()),
        ModelChoice::Default(gpt()),
        &ProviderSet::default(),
    )
    .expect_err("no openai endpoint");
    assert_eq!(
        error,
        ScoringError::MissingEndpoint {
            dialect: Dialect::OpenAi
        }
    );
    assert_eq!(error.setting(), "providers.openai.key_env");

    let error = Scorers::resolve(
        ModelChoice::Default(gpt()),
        ModelChoice::Explicit(claude()),
        &providers(&[Provider::OpenAi]),
    )
    .expect_err("no anthropic endpoint");
    assert_eq!(
        error,
        ScoringError::MissingEndpoint {
            dialect: Dialect::Anthropic
        }
    );
    assert_eq!(error.setting(), "providers.anthropic.key_env");
}

#[test]
fn a_default_model_without_an_endpoint_scores_heuristically() {
    let scorers = Scorers::resolve(
        ModelChoice::Default(gpt()),
        ModelChoice::Default(claude()),
        &ProviderSet::default(),
    )
    .expect("defaults never refuse");
    assert_eq!(scorers.judge(), None);
    assert_eq!(scorers.synth(), None);
    assert_eq!(scorers.models(), &Models::new(gpt(), claude()));
}

#[test]
fn each_role_calls_its_dialect_slot_or_the_proxy() {
    let set = providers(&[Provider::OpenAi, Provider::Proxy]);
    let scorers = Scorers::resolve(
        ModelChoice::Explicit(gpt()),
        ModelChoice::Explicit(claude()),
        &set,
    )
    .expect("both resolve");
    assert_eq!(scorers.judge(), set.get(Provider::OpenAi));
    assert_eq!(scorers.synth(), set.get(Provider::Proxy));
}

#[test]
fn a_default_model_with_an_endpoint_is_called() {
    let set = providers(&[Provider::Anthropic]);
    let scorers = Scorers::resolve(
        ModelChoice::Default(gpt()),
        ModelChoice::Default(claude()),
        &set,
    )
    .expect("defaults never refuse");
    assert_eq!(scorers.judge(), None);
    assert_eq!(scorers.synth(), set.get(Provider::Anthropic));
}

#[test]
fn every_scoring_mode_names_both_models() {
    let models = Models::new(gpt(), claude());
    let scorers = Scorers::resolve(
        ModelChoice::Default(gpt()),
        ModelChoice::Default(claude()),
        &ProviderSet::default(),
    )
    .expect("defaults");
    let full = ScoringMode::full(scorers);
    let retrieval = ScoringMode::RetrievalOnly(models.clone());
    let list = ScoringMode::list_only(
        models.clone(),
        &fresh(Some("runs/m.json")),
        &Repetition::once(),
    )
    .expect("list-only");
    for (mode, id) in [(full, "full"), (retrieval, "retrieval"), (list, "list")] {
        assert_eq!(mode.id(), id);
        assert_eq!(mode.models(), &models);
    }
}

#[test]
fn list_only_verifies_one_fresh_ingest_recorded_to_a_manifest() {
    let models = Models::new(gpt(), gpt());
    let recorded_fresh = fresh(Some("runs/m.json"));
    ScoringMode::list_only(models.clone(), &recorded_fresh, &Repetition::once())
        .expect("one recorded fresh ingest");

    let twice = Repetition::new(2, RepeatScope::Read, Tolerance::default(), &recorded_fresh)
        .expect("two reads");
    let namespace: Namespace = "eval".parse().expect("namespace");
    let manifest: ManifestPath = "runs/m.json".parse().expect("manifest");
    let refused = [
        (fresh(None), Repetition::once()),
        (recorded_fresh, twice),
        (
            RunTarget::existing(
                "eval/conv-42".parse().expect("space ref"),
                "SPACE_KEY".parse().expect("key env"),
                Some(IngestScope::new(TurnCap::All)),
                &namespace,
                &selection(Some("conv-42")),
            )
            .expect("existing"),
            Repetition::once(),
        ),
        (
            RunTarget::recorded(namespace.clone(), &namespace, &selection(None)).expect("recorded"),
            Repetition::once(),
        ),
        (
            RunTarget::replay(manifest, &selection(None)).expect("replay"),
            Repetition::once(),
        ),
    ];
    for (target, repetition) in refused {
        let error =
            ScoringMode::list_only(models.clone(), &target, &repetition).expect_err(target.id());
        assert_eq!(error, ScoringError::ListOnlyTarget, "{}", target.id());
        assert_eq!(error.setting(), "scoring.mode");
    }
}
