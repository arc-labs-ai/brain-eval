//! Selection over normalized rows in source order.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::EvalInstance;
use crate::bench::report::shape::DatasetBundle;
use crate::bench::space_manifest::CorpusSelector;

pub struct SelectedInstances {
    pub instances: Vec<EvalInstance>,
    pub groups: BTreeMap<String, Vec<usize>>,
    pub full_count: usize,
    pub matched_count: usize,
}

impl SelectedInstances {
    pub fn load(
        benchmark: &dyn Benchmark,
        path: &Path,
        selection: CorpusSelector<'_>,
    ) -> Result<(Self, Vec<DatasetBundle>), EvalError> {
        let mut ids = selection.question_ids.map(|ids| {
            ids.iter()
                .map(|id| (id.as_str(), false))
                .collect::<HashMap<_, _>>()
        });
        let mut full_count = 0;
        let mut matched_count = 0;
        let mut instances = Vec::new();
        let bundles = benchmark.visit_instances(path, &mut |instance| {
            full_count += 1;
            if !selection.only_conversation.is_none_or(|conversation| {
                instance.conversation_id.as_deref() == Some(conversation)
            }) || !selection
                .question_types
                .is_none_or(|types| types.iter().any(|tag| tag == instance.question_type.tag()))
            {
                return;
            }
            if let Some(ids) = &mut ids {
                let Some(found) = ids.get_mut(instance.question_id.as_str()) else {
                    return;
                };
                *found = true;
            }
            matched_count += 1;
            if matched_count > selection.offset
                && selection
                    .max_questions
                    .is_none_or(|limit| instances.len() < limit)
            {
                instances.push(instance);
            }
        })?;

        if let Some(missing) = selection.question_ids.into_iter().flatten().find(|id| {
            ids.as_ref()
                .is_some_and(|ids| ids.get(id.as_str()) == Some(&false))
        }) {
            return Err(EvalError::NotAResult(format!(
                "question ID {missing:?} was not found within the dataset and active filters"
            )));
        }
        if instances.is_empty() {
            return Err(EvalError::NotAResult(format!(
                "no questions selected from {full_count} dataset questions after filters, offset and limit ({matched_count} matched before pagination)"
            )));
        }
        let mut groups = BTreeMap::<String, Vec<usize>>::new();
        for (index, instance) in instances.iter().enumerate() {
            let key = instance
                .conversation_id
                .as_ref()
                .unwrap_or(&instance.question_id);
            if let Some(group) = groups.get_mut(key) {
                let first = &instances[group[0]];
                if first.conversation_id.is_some() != instance.conversation_id.is_some() {
                    return Err(EvalError::NotAResult(format!(
                        "selected conversation and standalone question share the key {key:?}"
                    )));
                }
                group.push(index);
            } else {
                groups.insert(key.clone(), vec![index]);
            }
        }
        Ok((
            Self {
                instances,
                groups,
                full_count,
                matched_count,
            },
            bundles,
        ))
    }

    pub fn concurrency(&self, requested: usize) -> usize {
        requested.max(1).min(self.groups.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::core::instance::{QuestionType, Session};
    use std::sync::Arc;

    struct Fixture {
        sessions: Arc<[Session]>,
        standalone_id: &'static str,
    }

    impl Benchmark for Fixture {
        fn id(&self) -> &'static str {
            "fixture"
        }

        fn display_name(&self) -> &'static str {
            "fixture"
        }

        fn url(&self) -> &'static str {
            ""
        }

        fn load(&self, _: &Path) -> Result<Vec<EvalInstance>, EvalError> {
            panic!("selection must use the visitor")
        }

        fn visit_instances(
            &self,
            _: &Path,
            emit: &mut dyn FnMut(EvalInstance),
        ) -> Result<Vec<DatasetBundle>, EvalError> {
            for (id, conversation, kind) in [
                ("a", Some("c1"), QuestionType::Temporal),
                ("b", Some("c1"), QuestionType::SingleHop),
                ("c", Some("c2"), QuestionType::SingleHop),
                ("d", Some("c1"), QuestionType::SingleHop),
                ("e", Some("c1"), QuestionType::SingleHop),
                (self.standalone_id, None, QuestionType::Temporal),
            ] {
                emit(EvalInstance {
                    question_id: id.into(),
                    question: String::new(),
                    answer: String::new(),
                    question_type: kind,
                    dataset_category: None,
                    conversation_id: conversation.map(str::to_owned),
                    sessions: Arc::clone(&self.sessions),
                });
            }
            Ok(Vec::new())
        }
    }

    fn fixture() -> Fixture {
        Fixture {
            sessions: Arc::from([Session {
                session_id: "history".into(),
                turns: Vec::new(),
            }]),
            standalone_id: "standalone",
        }
    }

    #[test]
    fn window_filters_first_preserving_order_complete_history_and_counts() {
        let dataset = fixture();
        let ids = ["e".to_owned(), "d".to_owned(), "b".to_owned()];
        let types = ["single_hop".to_owned()];
        let (selected, _) = SelectedInstances::load(
            &dataset,
            Path::new("."),
            CorpusSelector {
                only_conversation: Some("c1"),
                question_types: Some(&types),
                question_ids: Some(&ids),
                offset: 1,
                max_questions: Some(2),
            },
        )
        .unwrap();
        assert_eq!(selected.full_count, 6);
        assert_eq!(selected.matched_count, 3);
        assert_eq!(selected.instances[0].question_id, "d");
        assert_eq!(selected.instances[1].question_id, "e");
        assert!(Arc::ptr_eq(
            &selected.instances[0].sessions,
            &dataset.sessions
        ));
        assert!(Arc::ptr_eq(
            &selected.instances[1].sessions,
            &dataset.sessions
        ));
        assert_eq!(selected.concurrency(usize::MAX), 1);
    }

    #[test]
    fn requested_ids_excluded_by_a_filter_are_refused() {
        let ids = ["b".to_owned(), "c".to_owned()];
        let result = SelectedInstances::load(
            &fixture(),
            Path::new("."),
            CorpusSelector {
                only_conversation: Some("c1"),
                question_ids: Some(&ids),
                max_questions: Some(1),
                ..Default::default()
            },
        );
        assert!(matches!(result, Err(EvalError::NotAResult(msg)) if msg.contains("\"c\"")));
    }

    #[test]
    fn a_standalone_question_cannot_borrow_another_conversations_history() {
        let dataset = Fixture {
            standalone_id: "c1",
            ..fixture()
        };
        let result = SelectedInstances::load(&dataset, Path::new("."), CorpusSelector::default());
        assert!(matches!(result, Err(EvalError::NotAResult(msg)) if msg.contains("share the key")));
    }
}
