# Changelog

## [0.1.4](https://github.com/arc-labs-ai/brain-eval/compare/v0.1.3...v0.1.4) (2026-12-31)


### Fixes

* **beam, tests:** count BEAM off the file, and unstick a racing temp path ([74b2b8b](https://github.com/arc-labs-ai/brain-eval/commit/74b2b8b48a1ac999a543d7be726f6f4e546d5193))
* **beam:** give every turn of a session the date that session carries ([67231ab](https://github.com/arc-labs-ai/brain-eval/commit/67231abf56ac3cbf1442b5cdba22b013c42d54ca))
* **beam:** refuse a question with no grading target, and count what is really there ([8be2de3](https://github.com/arc-labs-ai/brain-eval/commit/8be2de349d03f9a3116934ac718d437e18ed5f49))
* **blackbox:** delete a throughput gate no passing server could satisfy ([502ca65](https://github.com/arc-labs-ai/brain-eval/commit/502ca658b75ab6088a0d42f803effaeafc51944a))
* **datasets:** one dataset directory, printed with what chose it ([f8cdb4f](https://github.com/arc-labs-ai/brain-eval/commit/f8cdb4f63ced8536cb61a38cf5b096fcee4ffb87))
* **datasets:** strip the index marker the converter never matched ([f2fd23c](https://github.com/arc-labs-ai/brain-eval/commit/f2fd23c693d8efd744af78e52fd4ce635ae4925f))
* **drain:** join stage completions on memory_id, which is the only key that matches ([c00d549](https://github.com/arc-labs-ai/brain-eval/commit/c00d5499f5a92f57e9cd7783b81ca11266f4cc6c))
* **judge:** grade binary, and grade an unanswerable question on the decline ([7e0a519](https://github.com/arc-labs-ai/brain-eval/commit/7e0a519cb3f050844dccb6195a4962344b969421))
* **locomo:** ingest sessions in numeric order, and count all 1,986 questions ([1c61668](https://github.com/arc-labs-ai/brain-eval/commit/1c616686d862f20087e7a6c6f5dfad417977e1ab))
* **locomo:** refuse a corpus that lost a session, and delete four false comments ([1040b8e](https://github.com/arc-labs-ai/brain-eval/commit/1040b8eaaaa1bc0fef72f965b9aa6b5b677555d8))
* **locomo:** score the right categories, and grade adversarial on refusing ([a0c98dd](https://github.com/arc-labs-ai/brain-eval/commit/a0c98dd9265b2994bade0a7caeefc5a9bc1f0481))
* **longmemeval:** order sessions by haystack_dates, and read abstention off the id ([9c4d0cb](https://github.com/arc-labs-ai/brain-eval/commit/9c4d0cb4fa3bd4788125adaaec6c84895adfbe27))
* **report:** call the p50 a p50, and measure the two columns it sits beside ([5f46930](https://github.com/arc-labs-ai/brain-eval/commit/5f46930a78743596608fcb9f3b53f4c053b3ac21))
* **report:** label categories off the loader, and refuse an unquotable comparison ([aa43933](https://github.com/arc-labs-ai/brain-eval/commit/aa439335d87bbf9e269eeccc032992a4e2317fcb))
* **server:** forward only the keys the rearchitecture accepts; docs state what Brain does ([b24b30a](https://github.com/arc-labs-ai/brain-eval/commit/b24b30ac12b49e1e4e8b0814b3c333809cd60a22))
* **server:** the env-file writer refuses a secret containing a newline, carriage return or NUL ([ceffb38](https://github.com/arc-labs-ai/brain-eval/commit/ceffb3806e679a062b039f82c8d5f8d104ed376a))


### Features

* **bench:** make a metric say when it was not measured, and add BEAM ([ed7fd13](https://github.com/arc-labs-ai/brain-eval/commit/ed7fd131f32105e7679356e196b75cad47aa1923))
* **bench:** score the statement retrieval lane ([e284ecd](https://github.com/arc-labs-ai/brain-eval/commit/e284ecde1c30a9b7d046dc6af451b12a416e8a5e))
* **brain-eval:** add detailed shareable HTML report ([8167344](https://github.com/arc-labs-ai/brain-eval/commit/8167344229f68ed9e8098fcd17753dd2ef9bb5d5))
* **cli:** reach beam, hash the synthesis prompt, and make CI able to build ([fb0fbda](https://github.com/arc-labs-ai/brain-eval/commit/fb0fbda3a1851629b13f7b0c7437c3b6fe1d2163))
* **cost:** account provider spend, and withhold a figure rather than publish a floor ([d5b4edf](https://github.com/arc-labs-ai/brain-eval/commit/d5b4edf72143fa307953e6141af7abb60f4b23d6))
* **drain:** name why the wait ended, and keep absence distinct from zero ([ac7e835](https://github.com/arc-labs-ai/brain-eval/commit/ac7e835619de850e3bc495ccd112e49a004c5483))
* **drain:** settle on the completion events the writes declared, not on a plateau ([1cdc9c9](https://github.com/arc-labs-ai/brain-eval/commit/1cdc9c9ded1649f4c5f7f0320c7a62af0822a77d))
* exchanges, write-time organization, occurrence model, speaker, contract sync ([a73fb00](https://github.com/arc-labs-ai/brain-eval/commit/a73fb00b60ba8ff12b116454c8d00e05d62212fb))
* fixed rearchuetcure of it ([9e887c9](https://github.com/arc-labs-ai/brain-eval/commit/9e887c91010175e3ff612c0c3adfca02b12f6c36))
* **manifest:** verify a reused corpus is the corpus the report names ([b279678](https://github.com/arc-labs-ai/brain-eval/commit/b27967885641715faf86f5fbd6f4ed482ffbc41d))
* **meta-judge:** measure the judge before trusting its verdicts ([8bd16d7](https://github.com/arc-labs-ai/brain-eval/commit/8bd16d7006cd84988a95ded4fe9145933e8781fe))
* **probe:** let --self-boot register a credential, and boot at all with a key ([1b54c45](https://github.com/arc-labs-ai/brain-eval/commit/1b54c451a2947d2011dc9154793400618e2f5c62))
* **report:** bound the per-dimension table and name the figure that governs the signal ([05a7af1](https://github.com/arc-labs-ai/brain-eval/commit/05a7af1e3c4b1e7c55dd90c32f29fde8facf9ece))
* **report:** every published figure is bounded, or says why it is not ([8a8562d](https://github.com/arc-labs-ai/brain-eval/commit/8a8562d92a5a7474723ed3810a0ba322f1ec2777))
* **report:** give the HTML artifact the refusals the text report already had ([01a8269](https://github.com/arc-labs-ai/brain-eval/commit/01a82699955704eaa983af4372abf2e0535c6c5c))
* **report:** print the figures the text report was computing and hiding ([907e556](https://github.com/arc-labs-ai/brain-eval/commit/907e556dfa19e3154091e4f229940e4ac01ad85c))
* **runner:** verify the corpus, bill every arm, and refuse only what Full forbids ([4632f95](https://github.com/arc-labs-ai/brain-eval/commit/4632f95acb0422d132aad62ea3f52fbb07153360))
* **scale:** open-loop latency mode that measures recall p99 while frame reclaim runs ([31bf3de](https://github.com/arc-labs-ai/brain-eval/commit/31bf3de4222adc295047619f58f633786339605b))
* **server:** embeddings come from the endpoint; the model volume carries only the GLiNER classifier ([948159f](https://github.com/arc-labs-ai/brain-eval/commit/948159f2883bc1093e251fa1c0e94dee7a390616))


### Refactoring

* **bench:** delete requires_synthesis, which signal_metric already says ([46a4cc6](https://github.com/arc-labs-ai/brain-eval/commit/46a4cc6fbccb081be6fb044dacf3a3430510ccc8))
* **blackbox:** collapse seven duplicated helpers, and keep the eighth apart ([5105c0a](https://github.com/arc-labs-ai/brain-eval/commit/5105c0aac04de0f1fe3628d95e6b2f63979df779))
* **client:** split the barrier, the server lifecycle and the harness ([8dffc12](https://github.com/arc-labs-ai/brain-eval/commit/8dffc123462eff99d58fa457930691fd56cf85a0))
* **client:** the RECALL ceiling is a fact about the wire, not a bench policy ([515691a](https://github.com/arc-labs-ai/brain-eval/commit/515691aae5525af8736b524f4438a8269a5ababb))
* **cli:** give the binary a directory, and split config and the llm client ([019e932](https://github.com/arc-labs-ai/brain-eval/commit/019e932bf87a753bfdb4ea461959059d7b474dd4))
* **config:** drop ENV_STAGE_SUBSCRIBE, which client now owns ([d5153d4](https://github.com/arc-labs-ai/brain-eval/commit/d5153d42c38816b5ba7e63a1134524eab79d08f5))
* **core:** move TurnRecord into client, and make the layering rule a test ([e20a6c2](https://github.com/arc-labs-ai/brain-eval/commit/e20a6c2be7d6d193347322377cba6112de4c2bc8))
* **datasets:** split the two file-backed loaders ([00cdf43](https://github.com/arc-labs-ai/brain-eval/commit/00cdf4327400421ead9f96ed3353a2dc3def0290))
* **manifest, blackbox:** split the corpus record and the system suites ([d4c6c80](https://github.com/arc-labs-ai/brain-eval/commit/d4c6c808b2ba75952c74575589f9565579bb1a8c))
* one file at every module root, and one integration-test binary ([5836eff](https://github.com/arc-labs-ai/brain-eval/commit/5836eff26d5a24058ea1b99dab996184db315ec0))
* **report:** one home for the refusals both renderers print ([be5976d](https://github.com/arc-labs-ai/brain-eval/commit/be5976dec7ab693ab107a5f04e423a5998b43684))
* **report:** split the report shape and its renderers by responsibility ([41d1b81](https://github.com/arc-labs-ai/brain-eval/commit/41d1b810b59591a2241ce2a55ef1c78b3ebcb6a6))
* **runner:** split the pipeline into its phases ([8234070](https://github.com/arc-labs-ai/brain-eval/commit/823407019cba59d97e6a4eee914d317e5cbf5593))
* **score:** split the aggregator, the meta-judge and the spread arithmetic ([735bcd1](https://github.com/arc-labs-ai/brain-eval/commit/735bcd1eead51a9da702a3c0436d637e63591a2b))


### Chores

* release 0.1.4 ([449c758](https://github.com/arc-labs-ai/brain-eval/commit/449c758b69bde8f900f691a42978786899dfa5af))

## [0.1.3](https://github.com/arc-labs-ai/brain-eval/compare/v0.1.2...v0.1.3) (2026-11-04)


### Fixes

* **deps:** take brain-db-sdk 0.4, which is what the server speaks ([#13](https://github.com/arc-labs-ai/brain-eval/issues/13)) ([edd9711](https://github.com/arc-labs-ai/brain-eval/commit/edd9711b26d3ed4caa82896c2374c5fcd68c6d6a))
* **live:** resolve credentials through a broker, so the live tier can boot ([#10](https://github.com/arc-labs-ai/brain-eval/issues/10)) ([4872463](https://github.com/arc-labs-ai/brain-eval/commit/4872463eac174d39c4320f3e1bcd4b983e322a92))
* **live:** stop forwarding the shard-wide key, which refuses the boot ([#11](https://github.com/arc-labs-ai/brain-eval/issues/11)) ([8a65a81](https://github.com/arc-labs-ai/brain-eval/commit/8a65a81d66b4f34c9b331bdbde9561a2f56dd7e7))

## [0.1.2](https://github.com/arc-labs-ai/brain-eval/compare/v0.1.1...v0.1.2) (2026-10-21)


### Fixes

* **live:** make the live suite boot its own servers and say why it failed ([0f4d7cd](https://github.com/arc-labs-ai/brain-eval/commit/0f4d7cd16c4bafff88b3c47938ba927bf18e092f))

## [0.1.1](https://github.com/arc-labs-ai/brain-eval/compare/v0.1.0...v0.1.1) (2026-10-21)


### Fixes

* **eval:** report MRR, and guard every retrieval stat against going unreported ([49a2e8b](https://github.com/arc-labs-ai/brain-eval/commit/49a2e8b9aaffc5842afbf722ef6e10ae0d44bee1))

## 0.1.0 (2026-10-21)


### ⚠ BREAKING CHANGES

* **tenancy:** the env vars and CLI flags above are renamed, and the persisted manifest's field is now `spaces` (was `agents`), so manifests written by an older --persist-agents run will not deserialise.

### Fixes

* **eval:** correct LongMemEval-S fetch URL + sharpen DMR guidance ([d1da744](https://github.com/arc-labs-ai/brain-eval/commit/d1da74457a76e3602c8104a48f30167818a445c9))
* **eval:** default RECALL top_k 10 → 50 (the accuracy bottleneck) ([05b762e](https://github.com/arc-labs-ai/brain-eval/commit/05b762ef5a47b83373f62affbeefadfcbce11b35))
* **eval:** deterministic Anthropic judge/synth (temperature 0) ([cbc5405](https://github.com/arc-labs-ai/brain-eval/commit/cbc5405b6d540a936b45939daeba0b3370dfeeef))
* **eval:** LLM judge fails fast + surfaces failures ([c661cd1](https://github.com/arc-labs-ai/brain-eval/commit/c661cd1cdc875908e00b00cf1fd1f2e9f1dbff1c))
* **eval:** LoCoMo loader accepts non-string answers ([0b83ed9](https://github.com/arc-labs-ai/brain-eval/commit/0b83ed974daf321de78b39dbc9ec35552686be90))
* **eval:** LoCoMo loader handles adversarial questions (no `answer`) ([995f2cd](https://github.com/arc-labs-ai/brain-eval/commit/995f2cdcde8d3aa86cb603c510cd426f48df9cd1))
* **eval:** LoCoMo loader tolerates the heterogeneous conversation map ([8ad1af3](https://github.com/arc-labs-ai/brain-eval/commit/8ad1af386cf8c905be9c3ba4413311bab03d170c))
* **eval:** raise LLM judge token budget to avoid truncated verdicts ([32f79e1](https://github.com/arc-labs-ai/brain-eval/commit/32f79e18a47163c3903fdb0aa5936b19c023f4d7))


### Features

* added brain eval ([51ffcbe](https://github.com/arc-labs-ai/brain-eval/commit/51ffcbe89cafa80176e0f4480c6848d1a59060a9))
* added loco bench mark ([25761e0](https://github.com/arc-labs-ai/brain-eval/commit/25761e04e037ba5fc65647afdbfc0da9f157aa7d))
* **eval/E1:** boot the full capability stack in the docker server ([e530991](https://github.com/arc-labs-ai/brain-eval/commit/e53099118fb02ee6c8f97b701d236086682825ae))
* **eval/E2:** typed-graph functional acceptance suite (live-verified) ([6e43c20](https://github.com/arc-labs-ai/brain-eval/commit/6e43c2013bb5255da3da25445b6b1a6ff40dc425))
* **eval/E3:** real concurrent throughput probe ([9c928d9](https://github.com/arc-labs-ai/brain-eval/commit/9c928d9e64f79541b1c8872a85d3f0deee54e3ff))
* **eval/E4:** kill-during-write chaos gate ([53e3376](https://github.com/arc-labs-ai/brain-eval/commit/53e3376eb65e2bb92b49ec19c429dfa5a4efdbbb))
* **eval/E5:** core-invariant acceptance gates ([e093543](https://github.com/arc-labs-ai/brain-eval/commit/e093543f76168dde1bb45cc2cb9c403ab18befa4))
* **eval/E6:** soak hardening + storage-footprint gate + 1M-scale config ([8bc0267](https://github.com/arc-labs-ai/brain-eval/commit/8bc026786b89085887ba9c96d0d60eebcc666bf8))
* **eval/E7:** CI live tier + recall regression gate ([5d517da](https://github.com/arc-labs-ai/brain-eval/commit/5d517dad6407b99cdcc7f897bed338f20336aa8b))
* **eval:** LLM answer synthesizer + shared LLM client ([6d007db](https://github.com/arc-labs-ai/brain-eval/commit/6d007db0662a0d6267d143d058b090e5036f6e18))
* **eval:** mandatory key auth — mint a data-plane key via admin HTTP ([2f6a61b](https://github.com/arc-labs-ai/brain-eval/commit/2f6a61b584442b22089e10c66857a5fdd4f651bd))
* **eval:** membership metric + stress datasets + LLM-judge honesty + prod hardening ([c39d8ea](https://github.com/arc-labs-ai/brain-eval/commit/c39d8eac6295079bec83b779298a117f70a647d4))
* **eval:** per-question-type judge prompts (v2) — match LongMemEval methodology ([bdcd75d](https://github.com/arc-labs-ai/brain-eval/commit/bdcd75d5f22ab112f8f204dd671a70e619c390fa))
* **eval:** published SDK, retrieval-only runs, correct answer-shape scoring ([63ae5a7](https://github.com/arc-labs-ai/brain-eval/commit/63ae5a785c3b2a2def20c2e521d03c8181eda873))
* **eval:** read-only / persist-agent mode — ingest once, read many ([0c60d66](https://github.com/arc-labs-ai/brain-eval/commit/0c60d66fd6599d7ba5fa249e92f16328a65c2c39))
* **eval:** real LLM-as-judge + dataset fetcher ([2953478](https://github.com/arc-labs-ai/brain-eval/commit/2953478e4f820098990e2bbcad14d2c61b823595))
* **eval:** staged write/read observability + LLM-as-judge + read-only agent reuse ([0f82f83](https://github.com/arc-labs-ai/brain-eval/commit/0f82f8373fe7f182badfedeb3bd25214b8e590d1))
* **eval:** temporal grounding — stamp LoCoMo session dates into ingest ([a8aa09a](https://github.com/arc-labs-ai/brain-eval/commit/a8aa09aef503bac54e710fb4f0e393cb82903768))
* **run:** incremental per-question JSONL tracking ([88255e6](https://github.com/arc-labs-ai/brain-eval/commit/88255e623d17e8367f33498d348548562a694122))
* **server:** boot the eval server under a real namespace ([0c115ed](https://github.com/arc-labs-ai/brain-eval/commit/0c115ed94ee77c3570de6939dbf90d58da185ef0))
* **synth:** resolve relative dates + enumerate set answers ([cd84b75](https://github.com/arc-labs-ai/brain-eval/commit/cd84b75dee064b9eafa8bd098a3dbd80aa2fb5a5))


### Refactoring

* **tenancy:** migrate to the space/session wire model; fix typed-graph scenarios ([ceb9a74](https://github.com/arc-labs-ai/brain-eval/commit/ceb9a74fb1247c1094e5b2a46ee4910e94594d3e))


### Tests and verification

* **diag:** retrieval rank/top_k probes ([b800497](https://github.com/arc-labs-ai/brain-eval/commit/b800497cd68690112ed6742cf9ef60883f78c70a))


### Documentation

* drop the eval/system-test plan doc; keep README + LICENSE only ([f182ac2](https://github.com/arc-labs-ai/brain-eval/commit/f182ac20dcd274ba7e2ea1bddd2e05c3c4c85fc2))


### Chores

* **release:** reset versioning to pre-1.0 and cut 0.1.0 ([68539bf](https://github.com/arc-labs-ai/brain-eval/commit/68539bfc740c108e20d980b68002b69345932c59))
