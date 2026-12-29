use super::*;
use crate::domain::{
    Answerability, Dialect, Endpoint, IngestScope, Limit, ModelChoice, ModelId, Models, Provider,
    ProviderBaseUrl, ProviderSet, Provisioning, Repetition, Role, RunTarget, Scorers, Selection,
    TurnCap, Window,
};

fn model() -> ModelId {
    ModelId::parse("gpt-6-mini", Role::Judge).expect("model")
}

fn models() -> Models {
    Models::new(model(), model())
}

fn prompts() -> PromptPins {
    PromptPins::new(
        "judge-v3".to_owned(),
        "a".repeat(64),
        "synth-v2".to_owned(),
        "b".repeat(64),
    )
}

fn profile() -> ProfilePin {
    ProfilePin::new(
        "round11".to_owned(),
        BTreeMap::from([("locomo".to_owned(), "c".repeat(64))]),
    )
}

fn top_k(k: usize) -> NonZeroUsize {
    NonZeroUsize::new(k).expect("nonzero")
}

fn full(providers: &ProviderSet) -> ScoringMode {
    ScoringMode::full(
        Scorers::resolve(
            ModelChoice::Default(model()),
            ModelChoice::Default(model()),
            providers,
        )
        .expect("defaults"),
    )
}

fn openai() -> ProviderSet {
    ProviderSet::default()
        .with(
            Provider::OpenAi,
            Endpoint::new(
                ProviderBaseUrl::parse(Dialect::OpenAi.base_url(), Provider::OpenAi).expect("base"),
                "OPENAI_API_KEY".parse().expect("key env"),
            ),
        )
        .expect("openai slot")
}

fn list_only() -> ScoringMode {
    let selection = Selection::new(
        None,
        None,
        None,
        Window::new(0, Limit::All),
        Answerability::Any,
    );
    let target = RunTarget::fresh(
        Provisioning::Service,
        Some("runs/m.json".parse().expect("manifest")),
        IngestScope::new(TurnCap::All),
        &selection,
    )
    .expect("recorded fresh target");
    ScoringMode::list_only(models(), &target, &Repetition::once()).expect("list-only")
}

fn hash(profile: Option<ProfilePin>, k: usize, scoring: &ScoringMode) -> String {
    hash_with(profile, k, true, scoring)
}

fn hash_with(
    profile: Option<ProfilePin>,
    k: usize,
    question_time: bool,
    scoring: &ScoringMode,
) -> String {
    Methodology::new(profile, top_k(k), question_time, scoring, prompts()).profile_sha256()
}

#[test]
fn equal_methods_hash_alike_as_lowercase_hex_sha256() {
    let scoring = full(&openai());
    let first = hash(Some(profile()), 10, &scoring);
    assert_eq!(first, hash(Some(profile()), 10, &scoring));
    assert_eq!(first.len(), 64);
    assert!(first
        .bytes()
        .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')));
}

#[test]
fn each_hashed_dimension_changes_the_hash() {
    let base = hash(Some(profile()), 10, &full(&openai()));
    let variants = [
        hash(None, 10, &full(&openai())),
        hash(Some(profile()), 5, &full(&openai())),
        hash_with(Some(profile()), 10, false, &full(&openai())),
        hash(Some(profile()), 10, &full(&ProviderSet::default())),
        hash(Some(profile()), 10, &ScoringMode::RetrievalOnly(models())),
        hash(Some(profile()), 10, &list_only()),
    ];
    for (at, variant) in variants.iter().enumerate() {
        assert_ne!(&base, variant, "variant {at}");
    }
    assert_ne!(
        variants[4], variants[5],
        "retrieval-only and list-only differ"
    );
}

/// A run that sends each question's asked-at instant and one that does not
/// are different methods, so their scores are never compared as alike.
#[test]
fn runs_with_and_without_question_time_do_not_share_a_hash() {
    let scoring = full(&openai());
    assert_ne!(
        hash_with(Some(profile()), 10, true, &scoring),
        hash_with(Some(profile()), 10, false, &scoring)
    );
}

#[test]
fn list_only_hashes_as_a_memory_list_check_not_retrieval_only() {
    let method = Methodology::new(None, top_k(10), true, &list_only(), prompts());
    assert!(!method.retrieval_only);
    assert!(method.verify_memory_list);
    assert!(!method.judge_enabled);
    assert!(!method.synth_enabled);
}

#[test]
fn retrieval_only_calls_no_model() {
    let method = Methodology::new(
        None,
        top_k(10),
        true,
        &ScoringMode::RetrievalOnly(models()),
        prompts(),
    );
    assert!(method.retrieval_only);
    assert!(!method.verify_memory_list);
    assert!(!method.judge_enabled);
    assert!(!method.synth_enabled);
}

#[test]
fn full_scoring_records_which_roles_call_a_model() {
    let called = Methodology::new(None, top_k(10), true, &full(&openai()), prompts());
    assert!(called.judge_enabled && called.synth_enabled);
    assert!(!called.retrieval_only && !called.verify_memory_list);
    let heuristic = Methodology::new(
        None,
        top_k(10),
        true,
        &full(&ProviderSet::default()),
        prompts(),
    );
    assert!(!heuristic.judge_enabled && !heuristic.synth_enabled);
    assert_eq!(heuristic.judge_model, "gpt-6-mini");
    assert_eq!(heuristic.synth_model, "gpt-6-mini");
}

#[test]
fn the_hash_input_is_compact_json_with_sorted_keys() {
    let method = Methodology::new(Some(profile()), top_k(10), true, &list_only(), prompts());
    let json = serde_json::to_string(&method).expect("serialises");
    let keys = [
        "\"dataset_sha256\"",
        "\"judge_enabled\"",
        "\"judge_model\"",
        "\"profile\"",
        "\"prompts\"",
        "\"judge_prompt_sha256\"",
        "\"judge_prompt_version\"",
        "\"synthesis_prompt_sha256\"",
        "\"synthesis_prompt_version\"",
        "\"question_time\"",
        "\"retrieval_only\"",
        "\"synth_enabled\"",
        "\"synth_model\"",
        "\"top_k\"",
        "\"verify_memory_list\"",
    ];
    let positions: Vec<usize> = keys
        .iter()
        .map(|key| json.find(key).unwrap_or_else(|| panic!("{key} in {json}")))
        .collect();
    assert!(positions.windows(2).all(|pair| pair[0] < pair[1]), "{json}");
    assert!(!json.contains(": ") && !json.contains(", "), "{json}");
}
