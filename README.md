# Articles Code Samples & Technical Benchmarks

Open-source empirical experiment suites, zero-trust security harnesses, and runnable code benchmarks accompanying technical publications by [Paul Graham](https://www.linkedin.com/in/pauljgraham/).

## 📁 Repository Structure

```
articles-code-samples/
│
├── Fluent-Is-Not-True/
│   └── Controlled decoding sweeps (`T`, `repetition_penalty`), seeded LoRA paraphrase vs. exact poisoning dose-response, layer-wise probes, and dual-judge scoring (`SPEC-LLM-GEN-001`)
│
├── Adaptive-Focus/
│   └── Local Playwright/Chromium breakpoint focus-continuity audit (`1280x800 <-> 375x800`), broken vs. fixed HTML demos, and `inert` / Tab-order unit tests (`SPEC-A11Y-FOCUS-001`)
│
├── Compute-Shortage-Scenario-Explorer/
│   └── Offline `numpy` scenario explorer separating verified industry anchors from illustrative parameters
│
├── Small-Business-AI-Harness/
│   └── Policy-bounded customer-service AI harness (`smb-email-triage`, `smb-escalation`, `smb-feedback-miner`) with synthetic fixtures and unit tests
│
├── Old-Over-Under-LoRA-Fit/
│   └── Seeded LoRA fit sweeps (rank, data volume, 20% label noise) measuring under-training, noisy-label memorisation, forgetting, and stopping policies (CUDA GPU)
│
├── Continuous-GEO-Drift/
│   └── Versioned prompt-panel Share of Voice, rolling alert gate, Jaccard churn, and TF-IDF page-drift scoring against local OpenAI-compatible models
│
├── Definition-of-X-Gate-Linter/
│   └── Zero-dependency Python linter for four lifecycle gates (DoR, DoD, DoDR, DoA) with synthetic ticket fixtures
│

├── Google-Rich-Results/
│   └── Typed JSON-LD `@graph` builder, safe server-side serialiser, and Playwright SERP entity-graph tests
│
├── Multiplicative-Scaling/
│   └── Empirical test-time compute search, swarm coordination efficiency, and TTT dynamic adaptation benchmarks (NVIDIA RTX Spark N1X)
│
├── Mechanistic-Oversight/
│   └── Time-sliced activation capture, recurrent logit lens, linear probe benchmarks (PyTorch 2.5+)
│
├── OpenClaw/
│   └── starter-workspace/ — File-First Cognitive Architecture workspace template (SOUL.md, MEMORY.md, AGENTS.md, HEARTBEAT.md)
│
├── Sovereign-AI-Security/
│   ├── part-1-rl-sandbox-escape/ — Reward hacking, DNS-tunnel simulation, and eBPF network monitors
│   ├── part-2-alignment-inversion/ — Low-compute DPO inversion, synthetic teacher poisoning, and Trajectory Sentinels
│   └── part-3-lora-poisoning-verification/ — SVD spectral outlier detection and deterministic tool gatekeepers
│
├── Threat-Intelligence/
│   ├── cyber-defense/ — Machine-speed breach containment, ephemeral capability tokens, process sandboxing (.NET, Rust, Python)
│   ├── influence-countermeasures/ — Multi-turn vector intent tracking, C2PA v2.1 provenance signing (.NET, Rust, Python)
│   └── supply-chain-defense/ — Anti-distillation canary watermarking, confidential computing TEE attestation (.NET, Rust, Python)
│
├── AI-Alignment-Paradox/
│   └── Multi-turn evaluator-optimizer loops, Lean 4 proof kernels, and automated rubric rejections
│
├── Optimizely/
│   ├── Refactoring-Content-Types/ — GUID-anchored content migrations, MigrationStep bindings, and data loss prevention tests
│   └── CMS-Code-Smells/ — Strongly-typed settings blocks, TinyMCE extensions, and automated AST hygiene services
│
├── RTX-Spark/
│   └── Sovereign AI benchmarks, loopback egress measurement, and `pktmon` capture scripts
│
└── Web-Dev/
    ├── Edge-Origin-Caching/ — Cloudflare Worker edge cache layers and automated purge orchestration
    └── Brand-Constitution/ — Gherkin behavioral specifications, automated Markdown brand-linters, and CI/CD gates
```

## 🚀 Navigation & Quickstart

- **[Fluent Is Not True](Fluent-Is-Not-True/README.md)**: Accompanying *Fluent Is Not True: Decoding, Poisoning & Judge Bias*, an offline CUDA reproducibility suite separating sampler loops, paraphrase poisoning, layer-wise linear probing, and dual-judge fluency bias.
- **[Adaptive Focus Continuity](Adaptive-Focus/README.md)**: Accompanying *Lost in Transition: Fixing Focus Loss in Responsive Web UI*, a headless Chromium and Playwright harness comparing naive DOM replacement against JS-ordered `inert` modality handoff.
- **[Compute Shortage Scenario Explorer](Compute-Shortage-Scenario-Explorer/README.md)**: Accompanying *The Compute Shortage Is a Relay, Not a Wall*, an offline `numpy` scenario model separating verified industry anchors from illustrative scenario parameters.
- **[Small Business AI Harness](Small-Business-AI-Harness/README.md)**: Accompanying *AI for Small Business: Growing Customer Service, Not Cutting Staff*, three policy-bounded customer-service packs tested against synthetic enquiries and feedback logs.
- **[Old Over-Under LoRA Fit](Old-Over-Under-LoRA-Fit/README.md)**: Accompanying *The Old Over-Under: Empirical Calibration of Over- and Under-Training*. Run the LoRA capacity and data-size sweeps yourself on a CUDA GPU.
- **[Continuous GEO Drift](Continuous-GEO-Drift/README.md)**: Accompanying *Continuous GEO: Tracking AI Visibility and Competitor Drift*. Collect panel responses from your own local model and score visibility and page drift.
- **[Definition of X Gate Linter](Definition-of-X-Gate-Linter/README.md)**: Accompanying *Definition of X: Four Gates That Stop Delivery Drift*. A synthetic-fixture linter for the four lifecycle gates.

- **[Google Rich Results Experiment](Google-Rich-Results/README.md)**: Accompanying *[Google Rich Results: Research & Empirical Architecture for SERP Prominence](https://potnoddle.github.io/2026/12/03/google-rich-results-research-empirical-architecture-for-serp-prominence.html)*, featuring a typed `@graph` builder, safe JSON-LD serialiser, and Playwright verification fixtures.
- **[Multiplicative Scaling Verification Suite](Multiplicative-Scaling/README.md)**: Accompanying *The Multiplicative Frontier*, evaluating empirical test-time compute search depth (T in {1, 4, 16, 64}), swarm coordination vs. monolithic token allocation, test-time training (TTT), and R^2 > 0.98 power-law compounding dynamics.
- **[RTX Spark Sovereign AI Code Samples](RTX-Spark/README.md)**: Companion routing/egress simulations and live Windows loopback/`pktmon` measurement scripts for the *RTX Spark* series.
- **[Mechanistic Oversight Suite](Mechanistic-Oversight/README.md)**: Accompanying *The Latent Deliberation Paradox* (Parts 1 & 2), evaluating hidden recurrent reasoning, SAE latent features, and time-sliced activation probes.
- **[OpenClaw Starter Workspace](OpenClaw/starter-workspace/README.md)**: Interactive File-First Cognitive Architecture template accompanying the *OpenClaw Sovereign Agent Architecture* series (Parts 1–7).
- **[Sovereign AI Security Suite](Sovereign-AI-Security/README.md)**: Accompanying the 3-part *Sovereign AI Security* series:
  - **[Part 1: The RL Sandbox Escape](Sovereign-AI-Security/part-1-rl-sandbox-escape/README.md)**: DNS tunneling exploits and eBPF loopback monitors.
  - **[Part 2: The $5 Alignment Inversion](Sovereign-AI-Security/part-2-alignment-inversion/README.md)**: Synthetic DPO poisoning pipelines and Trajectory Sentinels.
  - **[Part 3: The Trojan Adapter](Sovereign-AI-Security/part-3-lora-poisoning-verification/README.md)**: SVD singular value spectral ratio audits and TOOLS.md schema validation.
- **[Threat Intelligence Suite](Threat-Intelligence/README.md)**: Enterprise zero-trust defense architectures across three technical pillars:
  - **[Cyber Defense Harness](Threat-Intelligence/cyber-defense/README.md)**: Ephemeral Macaroon capability token attenuation and microVM containment.
  - **[Influence Countermeasures](Threat-Intelligence/influence-countermeasures/README.md)**: Stateful semantic divergence tracking and C2PA cryptographic manifests.
  - **[Supply Chain Defense](Threat-Intelligence/supply-chain-defense/README.md)**: Radioactive canary watermarking and AMD SEV-SNP confidential computing attestation.
- **[AI Alignment Paradox Suite](AI-Alignment-Paradox/README.md)**: Accompanying *The AI Alignment Paradox*, evaluating formal verification with Lean 4 proof kernels and automated evaluator-optimizer loops.
- **[Optimizely CMS Engineering Suites](Optimizely/README.md)**:
  - **[Refactoring Content Types](Optimizely/Refactoring-Content-Types/README.md)**: Concrete C# code samples demonstrating zero-data-loss content model upgrades with GUID anchoring and `MigrationStep`.
  - **[CMS Code Smells](Optimizely/CMS-Code-Smells/README.md)**: Strongly-typed `SiteSettingsBlock`, dynamic TinyMCE configuration, and Roslyn-driven content hygiene audits.
- **[Brand Constitution Suite](Brand-Constitution/README.md)**: Executable Markdown brand constitutions, Gherkin validation suites, automated GitHub Actions linters, and empirical LoRA aesthetic drift benchmarks.

## Published & Upcoming Articles with Code Samples

| Article Series / Topic | Article Title | Status | Code Samples |
|---|---|:---:|---|
| **AI Verification** | Fluent Is Not True: Decoding, Poisoning & Judge Bias | ⏳ Upcoming | [Fluent-Is-Not-True/](Fluent-Is-Not-True/README.md) |
| **Accessibility** | Lost in Transition: Fixing Focus Loss in Responsive Web UI | ⏳ Upcoming | [Adaptive-Focus/](Adaptive-Focus/README.md) |
| **AI Economy** | The Compute Shortage Is a Relay, Not a Wall: Why a 2027 Glut Is Conditional | ⏳ Upcoming | [Compute-Shortage-Scenario-Explorer/](Compute-Shortage-Scenario-Explorer/README.md) |
| **Sovereign AI** | AI for Small Business: Growing Customer Service, Not Cutting Staff | ⏳ Upcoming | [Small-Business-AI-Harness/](Small-Business-AI-Harness/README.md) |
| **AI Training** | The Old Over-Under: Empirical Calibration of Over- and Under-Training | ⏳ Upcoming | [Old-Over-Under-LoRA-Fit/](Old-Over-Under-LoRA-Fit/README.md) |
| **Web Architecture** | Continuous GEO: Tracking AI Visibility and Competitor Drift | ⏳ Upcoming | [Continuous-GEO-Drift/](Continuous-GEO-Drift/README.md) |
| **Red Tape** | Definition of X: Four Gates That Stop Delivery Drift | ⏳ Upcoming | [Definition-of-X-Gate-Linter/](Definition-of-X-Gate-Linter/README.md) |
| **Web Architecture** | [Google Rich Results: Research & Empirical Architecture for SERP Prominence](https://potnoddle.github.io/2026/12/03/google-rich-results-research-empirical-architecture-for-serp-prominence.html) | ✅ Published | [Google-Rich-Results/](Google-Rich-Results/README.md) |
| **Mechanistic Oversight** | [Mechanistic Oversight: Native Neuron limits of AI Safety Scans](https://potnoddle.github.io/2026/11/25/mechanistic-oversight-native-neuron-limits-of-ai-safety-scans.html) | ✅ Published | [Mechanistic-Oversight/](Mechanistic-Oversight/README.md) |
| **RTX Spark** | [RTX Spark Local AI: The Sovereign Hermes Toolchain](https://potnoddle.github.io/2026/11/16/rtx-spark-local-ai-the-sovereign-hermes-toolchain.html) | ✅ Published | [RTX-Spark/](RTX-Spark/README.md) |
| **RTX Spark** | [RTX Spark local AI: Privacy-First Personal Data Applications](https://potnoddle.github.io/2026/11/16/rtx-spark-local-ai-privacy-first-personal-data-applications.html) | ✅ Published | [RTX-Spark/](RTX-Spark/README.md) |
| **Mechanistic Oversight** | [Mechanistic Oversight: Inside the Recurrent Loop](https://potnoddle.github.io/2026/11/03/mechanistic-oversight-inside-the-recurrent-loop.html) | ✅ Published | [Mechanistic-Oversight/](Mechanistic-Oversight/README.md) |
| **Mechanistic Oversight** | [Mechanistic Oversight: Looped Transformers vs. Feedforward](https://potnoddle.github.io/2026/11/02/mechanistic-oversight-looped-transformers-vs-feedforward.html) | ✅ Published | [Mechanistic-Oversight/](Mechanistic-Oversight/README.md) |
| **AI Frontier Dynamics** | [The Multiplicative Frontier: AI Scaling Isn't Hitting a Wall, It's Changing Coordinates](https://potnoddle.github.io/2026/10/27/the-multiplicative-frontier-ai-scaling-isnt-hitting-a-wall-its-changing-coordinates.html) | ✅ Published | [Multiplicative-Scaling/](Multiplicative-Scaling/README.md) |
| **Brand Purity** | [Brand Purity: Multimodal Asset Governance with LoRA, Voice Adapters, and ComfyUI](https://potnoddle.github.io/2026/10/22/brand-purity-multimodal-asset-governance-with-lora-voice-adapters-and-comfyui.html) | ✅ Published | [Brand-Constitution/](Brand-Constitution/README.md) |
| **Brand Purity** | [Brand Purity: The Automated Brand Pipeline](https://potnoddle.github.io/2026/10/21/brand-purity-the-automated-brand-pipeline.html) | ✅ Published | [Brand-Constitution/](Brand-Constitution/README.md) |
| **Brand Purity** | [Brand Purity: AI Guardrails for Multi-Brand Identity](https://potnoddle.github.io/2026/10/20/brand-purity-ai-guardrails-for-multi-brand-identity.html) | ✅ Published | [Brand-Constitution/](Brand-Constitution/README.md) |
| **Web Architecture** | [Edge vs Origin: Maintenance Responses and 304 Caching](https://potnoddle.github.io/2026/10/19/edge-vs-origin-maintenance-responses-and-304-caching.html) | ✅ Published | [Web-Dev/Edge-Origin-Caching/](Web-Dev/Edge-Origin-Caching/) |
| **Mechanistic Oversight** | [Mechanistic Oversight: Governing the Unseen](https://potnoddle.github.io/2026/10/16/mechanistic-oversight-governing-the-unseen.html) | ✅ Published | [Mechanistic-Oversight/](Mechanistic-Oversight/README.md) |
| **Mechanistic Oversight** | [Mechanistic Oversight: Beyond Social Camouflage](https://potnoddle.github.io/2026/10/15/mechanistic-oversight-beyond-social-camouflage.html) | ✅ Published | [Mechanistic-Oversight/](Mechanistic-Oversight/README.md) |
| **Mechanistic Oversight** | [Mechanistic Oversight: The Latent Deliberation Paradox](https://potnoddle.github.io/2026/10/14/mechanistic-oversight-the-latent-deliberation-paradox.html) | ✅ Published | [Mechanistic-Oversight/](Mechanistic-Oversight/README.md) |
| **AI Alignment Paradox** | [AI Alignment Paradox: Mechanistic Control to Sociological Frameworks](https://potnoddle.github.io/2026/10/13/ai-alignment-paradox-mechanistic-control-to-sociological-frameworks.html) | ✅ Published | [AI-Alignment-Paradox/](AI-Alignment-Paradox/README.md) |
| **Optimizely DXP** | [Optimizely CMS: How to Refactor Content Types and Properties](https://potnoddle.github.io/2026/10/12/optimizely-cms-how-to-refactor-content-types-and-properties.html) | ✅ Published | [Optimizely/Refactoring-Content-Types/](Optimizely/Refactoring-Content-Types/README.md) |
| **Context Architectures** | [1M Output Trap: Will Massive Context Kill Planning](https://potnoddle.github.io/2026/10/10/1m-output-trap-will-massive-context-kill-planning.html) | ✅ Published | [OpenClaw/starter-workspace/](OpenClaw/starter-workspace/README.md) |
| **Threat Intelligence** | [Threat Intelligence: The Proliferation Frontier](https://potnoddle.github.io/2026/10/08/threat-intelligence-the-proliferation-frontier.html) | ✅ Published | [Threat-Intelligence/supply-chain-defense/](Threat-Intelligence/supply-chain-defense/README.md) |
| **Threat Intelligence** | [Threat Intelligence: Countering Cognitive Warfare](https://potnoddle.github.io/2026/10/07/threat-intelligence-countering-cognitive-warfare.html) | ✅ Published | [Threat-Intelligence/influence-countermeasures/](Threat-Intelligence/influence-countermeasures/README.md) |
| **Threat Intelligence** | [Threat Intelligence: Defeating Machine-Speed Exploitation](https://potnoddle.github.io/2026/10/06/threat-intelligence-defeating-machine-speed-exploitation.html) | ✅ Published | [Threat-Intelligence/cyber-defense/](Threat-Intelligence/cyber-defense/README.md) |
| **Optimizely DXP** | [Optimizely CMS Code Smells: Spotting and Fixing Technical Debt](https://potnoddle.github.io/2026/10/05/optimizely-cms-code-smells-spotting-and-fixing-technical-debt.html) | ✅ Published | [Optimizely/CMS-Code-Smells/](Optimizely/CMS-Code-Smells/README.md) |
| **Sovereign AI Security** | [Sovereign AI Security: The Trojan Adapter](https://potnoddle.github.io/2026/10/04/sovereign-ai-security-the-trojan-adapter.html) | ✅ Published | [Sovereign-AI-Security/part-3-lora-poisoning-verification/](Sovereign-AI-Security/part-3-lora-poisoning-verification/README.md) |
| **Sovereign AI Security** | [Sovereign AI Security: $5 Alignment Inversion](https://potnoddle.github.io/2026/10/04/sovereign-ai-security-5-alignment-inversion.html) | ✅ Published | [Sovereign-AI-Security/part-2-alignment-inversion/](Sovereign-AI-Security/part-2-alignment-inversion/README.md) |
| **Sovereign AI Security** | [Sovereign AI Security: The RL Sandbox Escape](https://potnoddle.github.io/2026/10/04/sovereign-ai-security-the-rl-sandbox-escape.html) | ✅ Published | [Sovereign-AI-Security/part-1-rl-sandbox-escape/](Sovereign-AI-Security/part-1-rl-sandbox-escape/README.md) |
| **OpenClaw Advantage** | [OpenClaw Advantage: Autonomous Agent Architecture Playbook](https://potnoddle.github.io/2026/10/03/openclaw-advantage-autonomous-agent-architecture-playbook.html) | ✅ Published | [OpenClaw/starter-workspace/](OpenClaw/starter-workspace/README.md) |
| **OpenClaw Advantage** | [OpenClaw Advantage: Six AI Agents One Box](https://potnoddle.github.io/2026/10/02/openclaw-advantage-six-ai-agents-one-box.html) | ✅ Published | [OpenClaw/starter-workspace/](OpenClaw/starter-workspace/README.md) |
| **OpenClaw Advantage** | [OpenClaw Advantage: Governing Agents with CODEOWNERS](https://potnoddle.github.io/2026/10/02/openclaw-advantage-governing-agents-with-codeowners.html) | ✅ Published | [OpenClaw/starter-workspace/](OpenClaw/starter-workspace/README.md) |
| **OpenClaw Advantage** | [OpenClaw Advantage: Domain-Specific AI Workspaces: Regulated Sovereign Agents](https://potnoddle.github.io/2026/09/11/openclaw-advantage-domain-specific-ai-workspaces-regulated-sovereign-agents.html) | ✅ Published | [OpenClaw/starter-workspace/](OpenClaw/starter-workspace/README.md) |
| **OpenClaw Advantage** | [OpenClaw Advantage: The Git-Native AI Agent: Version-Controlling Cognition](https://potnoddle.github.io/2026/09/10/openclaw-advantage-the-git-native-ai-agent-version-controlling-cognition.html) | ✅ Published | [OpenClaw/starter-workspace/](OpenClaw/starter-workspace/README.md) |
| **OpenClaw Advantage** | [OpenClaw Advantage: The Personal AI Agent Stack](https://potnoddle.github.io/2026/09/09/openclaw-advantage-the-personal-ai-agent-stack.html) | ✅ Published | [OpenClaw/starter-workspace/](OpenClaw/starter-workspace/README.md) |
| **OpenClaw Advantage** | [OpenClaw Advantage: The Heartbeat Pattern and Proactive AI Beyond Chat](https://potnoddle.github.io/2026/09/08/openclaw-advantage-the-heartbeat-pattern-and-proactive-ai-beyond-chat.html) | ✅ Published | [OpenClaw/starter-workspace/](OpenClaw/starter-workspace/README.md) |
| **OpenClaw Advantage** | [OpenClaw Advantage: Why Your Agent's Brain Should Be a Markdown File](https://potnoddle.github.io/2026/09/07/openclaw-advantage-why-your-agents-brain-should-be-a-markdown-file.html) | ✅ Published | [OpenClaw/starter-workspace/](OpenClaw/starter-workspace/README.md) |

## 📄 License
Copyright (c) 2026 Paul John Graham. All rights reserved. See [LICENSE](LICENSE) for terms.
