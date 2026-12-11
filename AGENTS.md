# Vault navigation and agent instructions

## Start here

- [README](README.md): the vault's purpose and organization.
- [Natural language processing](nlp.md): course overview, NLP lecture outline, and archived assignments and project.
- [GPU architecture and programming](gpu_architecture.md): course overview and GPU lecture outline.
- [Geometric modeling in computer graphics](geometric_modeling.md): course overview and archived 3D geometric modeling assignments.

The subject overviews link to their lecture notes and derivation companions. The instructions below explain how to maintain this vault.

## Purpose and scope

This repository is a personal Markdown vault holding the owner's context, knowledge, and the connections within that knowledge. It supports personal review and provides useful context for agents. It is used with Obsidian and should remain easy to navigate in a terminal.

The scope extends beyond coursework to professional work, personal projects, hobbies, and other areas of life. Let the organization grow with the material the owner adds; do not assume the whole vault should follow a course structure.

## Note size and organization

- Prefer a small number of substantial, cohesive notes over many tiny topic files.
- For coursework, default to one note per lecture. Use headings within that note for concepts, examples, and supporting details.
- Keep lecture topics together unless multiple major concepts benefit from separate, substantial notes. Put lengthy foundational derivations and proofs in substantial companion notes, linked directly from the relevant lecture section.
- Apply the same principle elsewhere: choose a meaningful unit such as a project or broad subject, and keep related details together.
- Do not create a separate file for every definition, formula, technique, or minor subtopic. Existing fine-grained notes are not a template to reproduce.
- Keep notes focused and useful for review; preferring larger units does not mean adding unnecessary detail.
- For lecture PDF conversions, deliver the lecture Markdown notes and substantial derivation notes where needed, and maintain the navigation hierarchy below. Do not add review guides, generated quizzes, separate index notes, source/coverage reports, graph files, relationship proposals, or JSON context exports unless newly requested.
- Prefer plain headings, prose, equations, and useful examples. Avoid unnecessary frontmatter and decorative callouts in lecture and derivation notes; assignment, project, and blog-pipeline notes use only the minimal handoff YAML frontmatter defined below.

## Course content scope

- Course notes and their overview notes preserve reusable subject knowledge. Omit course logistics unless explicitly requested: grading, exam schedules and formats, deadlines, submission platforms and procedures, assignment requirements, group sizes and contribution rules, project administration, attendance, office hours, enrollment prerequisites, and course-specific LLM-use policies.
- Retain technical concepts, applications, mathematical foundations, algorithms, practical tools, worked examples, proofs, and derivations. Course identifiers may remain for organization; learning dependencies between technical topics are useful knowledge rather than administrative requirements.
- A lecture dominated by logistics may produce a short note once that material is removed. Do not pad it or treat omitted administration as a substantive coverage gap.

## Lecture depth, derivations, and quality

- The preference for fewer files concerns organization, not a strict word limit. A short synopsis or list of topic names is insufficient when the lecture teaches substantial methods or mathematics.
- Preserve important explanations, training objectives, method steps, foundational derivations, proofs, assumptions, and representative examples. The notes and their linked companions should retain enough information to understand the lecture after the PDFs are deleted.
- Apply this depth standard during the initial conversion of new material. Do not wait for the owner to request a quality check or point out missing mathematics before preserving it.
- Foundational mathematics is important to the owner. Define notation, state assumptions, and show the intermediate reasoning needed to reproduce a derivation or proof; do not retain only the final formula.
- Keep brief derivations, short calculations, and representative worked examples inside the lecture. Group closely related lengthy derivations in one substantial companion note rather than creating a file for every equation or calculation. Create these companions as part of the conversion without needing a separate request.
- Keep the problem setup, main results, and their interpretation in the lecture. Place a direct link to the relevant companion heading in the section where the result is introduced, and include a return link from the companion to the lecture. A generic further-reading link at the end is insufficient.
- A derivation companion must explain its notation and assumptions, show intermediate algebra or chain-rule steps, justify its conclusion, and address relevant boundary cases. A worked calculation should show how to reach the answer rather than only stating it.
- Match depth to the material: explain central methods and derivations thoroughly, while keeping survey topics proportionate. Repeated slides and incidental listings may be condensed without losing the lecture's substantive lessons.
- Before completing a conversion, compare the resulting lecture and companions with the source for correctness, substantive coverage, and explanatory depth. Correct final formulas alone do not establish that a conversion is complete. Preserve source-taught proofs and the reasoning needed to reproduce central methods; keep survey mentions and explicitly skipped material proportionate.
- Check mathematical signs, dimensions, assumptions, limiting cases, and worked arithmetic; use numerical gradient or other computational checks where useful. Correct source mistakes rather than copying them into the notes.
- Verify new and affected links, including companion heading anchors and return links. Include every companion in its subject overview and update the root README as required below. Keep verification findings in the task response rather than adding source/coverage reports to the vault.

## Vault navigation

- Use the root `AGENTS.md` as both the central navigation node and the agent instruction file. Keep links to `README.md` and each subject or area overview in its opening navigation section. Do not recreate a separate index note.
- Keep broad subject overview notes at the root, such as `nlp.md` and `gpu_architecture.md`. For a course, include its overview, topics, educational goals, and a concise linked outline of every note belonging to it, including substantial derivation companions.
- Follow the hierarchy: `AGENTS.md` → subject overview → lecture or other substantive notes. The README introduces the vault and links to the subject overviews; detailed note listings belong in those overviews.
- When adding or converting material, update the relevant subject outline and the root README in the same task. Add a navigation link in `AGENTS.md` when creating a new subject or area overview. Preserve the subject information in the owner's supplied course descriptions while omitting administration as instructed above, and do not create empty nodes for syllabus topics without notes.

## Links and knowledge graphs

- Keep initial linking sparse and intentional. Include links for the navigation hierarchy, major concept notes split from a parent note, or its derivation/proof companion notes.
- The owner will evaluate broader connections later. Do not proactively add numerous links between lectures, topics, courses, projects, or life areas merely because they appear related.
- Do not infer speculative relationships or build a dense knowledge graph by default. Add broader connections when the owner requests or identifies them.
- When a graph is requested, favor broad, meaningful concepts as nodes rather than every small topic. Follow the requested scope without expanding it across the vault.

## File conventions and editing

- Use descriptive filenames without spaces. Use lowercase snake_case for content Markdown files and directories, including acronyms (for example, `gpu_memory_and_performance.md`); retain conventional root filenames `AGENTS.md` and `README.md`.
- For numbered lecture notes, start the filename with the zero-padded number (and suffix where applicable), followed by the topic; omit the `lecture_` prefix. Examples: `06_word2vec.md` and `01a_history_and_representations.md`.
- Use Obsidian-compatible Markdown and working internal links while keeping the text readable outside Obsidian.
- Lecture notes must stand alone after the source PDFs are deleted. Omit PDF citations, links, page references, source metadata, and coverage sections. Do not delete the original PDFs unless requested; the owner may remove them later.
- Do not invent personal context, experiences, or preferences for the owner.
- Apply these guidelines to the work requested. Do not reorganize existing notes, rename unrelated files, or rewrite existing graphs solely to enforce these instructions.
- Preserve the owner's edits and unrelated repository changes.

## Root README maintenance

- Read the root `README.md` before converting any new material into Markdown, alongside these instructions, to understand the vault's current organization.
- Every task that converts new material into Markdown must also update the root `README.md` in the same task, whether it creates new notes or adds the material to existing notes. This is required even when the owner does not explicitly ask for a README update. The conversion is not complete until the README reflects the resulting notes.
- Add or adjust concise descriptions and working links under the appropriate subject or area so the new material is easy to find; add a new area when the material warrants it. Verify affected README links before finishing.
- Keep the README a brief overview and navigation entry point. Do not turn it into a review guide, source/coverage report, or detailed knowledge graph, and do not list areas that have no notes yet.
- Reflect the notes that actually exist, preserve unrelated entries, and keep navigation links current when notes are renamed or reorganized within the requested work.

## Assignment and project archival (Agent 1: Assignment Archivist)

When archiving completed coursework or projects from `../SFU_Fall_2026/` into this vault, obey the workspace-wide read-only, anti-hallucination, privacy, and Git safety rules in `../AGENTS.md` alongside the vault conventions below.

### Course folder and overview mapping

- Map `SFU_Fall_2026` courses to root subject overviews and `snake_case` directories:
  - `cmpt413` (CMPT 413/713): `nlp.md` → `natural_language_processing_cmpt_413/`
  - `cmpt479` (CMPT 479/982): `gpu_architecture.md` → `gpu_architecture_and_programming_cmpt_479/`
  - `cmpt464` (CMPT 464/764): `geometric_modeling.md` → `geometric_modeling_cmpt_464/`
  - `cmpt419` (CMPT 419): `trustworthy_ai.md` → `trustworthy_ai_cmpt_419/`
- When creating the first note for a course that lacks a subject overview, create its root overview note and directory, link it under `## Start here` in this `AGENTS.md`, and add it to `README.md` in the same task.
- In each subject overview note, list archived coursework under `## Assignments and projects` (keeping lecture notes under `## Note outline` and standalone blog essays such as `cuda_fundamentals_blog.md` under `## Blog`).

### Existing draft search and non-destructive merge

- Before creating a new note, search the vault (`README.md`, subject overviews, `<course_dir>/*.md`, and existing blog drafts such as `gpu_architecture_and_programming_cmpt_479/cuda_fundamentals_blog.md`) for partial drafts or overlapping notes.
- If a matching draft exists, **merge rather than overwrite**: preserve the owner's existing prose, voice, headings, and personal takeaways, and weave missing mathematical definitions, implementation details, verified benchmarks, and visuals around them. Only alter existing sentences to fix an objective technical error, and report any such fix in the task summary.

### Handoff frontmatter schema

- Apply this YAML frontmatter to assignment, project, and blog-pipeline notes (leave pure lecture and derivation notes without workflow frontmatter unless opted in). Use YAML booleans (`false` / `true`) for `blog-ready-status` and `published` so they render as clickable checkboxes in Obsidian Properties:

```yaml
---
title: "Descriptive Technical Title"
course: CMPT 479/982
type: assignment          # assignment | project | blog-draft
blog-ready-status: false  # Checkbox: false until Luan approves for publishing
published: false          # Checkbox: set to true by Agent 2 after publishing
slug: descriptive-kebab-slug
publish_target: blog      # blog | project | both
date: YYYY-MM-DD          # Assignment/project completion date (report date or last SFU_Fall_2026 commit date)
updated: YYYY-MM-DD       # Date this vault note was created or edited
tags:
  - cmpt479
  - cuda/gemm
---
```

- **Determining `date`**: Set `date` to the actual completion date of the assignment or project in `../SFU_Fall_2026/` (not today's archiving date): use an explicit date recorded in the assignment report/`README.md` if present, otherwise run read-only `git -C ../SFU_Fall_2026 log -1 --format=%cs -- <assignment_path>` to get its final commit date.
- Optional fields: `coauthors: ["Full Name"]` (added only by the owner when group-project co-authors should be credited publicly), plus `published_url` and `published_date` (written by Agent 2 after publishing).
- **State machine boundary**: Agent 1 must always write `blog-ready-status: false` and `published: false` (never string values and never `true`). Only Luan checks `blog-ready-status: true` in Obsidian, and only Agent 2 checks `published: true`.

### Assignment and project note structure

- Default to one substantial, standalone note per assignment or project, named by technical topic in lowercase `snake_case` (for example, `tiled_and_vectorized_cuda_gemm.md`, `neural_implicit_shapes_imnet.md`, `isosurface_extraction_dual_contouring.md`, `gptq_cuda_quantization.md`) rather than `hw3.md` or `assignment_1.md`.
- Strip all student/computing IDs (`ltn7`, teammate IDs), instructor/TA names, grades, deadlines, Coursys/Gradescope/Notion URLs, and homework question numbers (`Q1`, `P2.4`). Paraphrase prompts into self-contained engineering or modeling problems.
- Cover five cohesive areas using descriptive technical headings suited to the work:
  1. **Problem and motivation**: What task or system problem is solved and why naive baselines are inadequate.
  2. **Mathematical and architectural foundations**: Notation, objective functions, geometric/statistical/hardware models, and core equations. Link to existing vault lecture or derivation notes via sparse `[[wikilinks]]` where directly relevant.
  3. **Implementation details**: Concrete walkthrough of what was built in `src/`, `answer/`, `csrc/`, or notebooks—data layouts, model/kernel structure, thread/tile mappings, boundary conditions, and short illustrative code excerpts from the owner's implementation.
  4. **Experimental results and visuals**: Report measured numbers directly from the assignment's reports, `README.md`, logs, or CSVs as authoritative facts (assignments ran on school machines that are no longer reproducible). State whatever hardware, input size, and measurement scope *was* recorded (for example, kernel-only CUDA event time vs. host transfers; dev set vs. test set), and omit unrecorded environment metadata rather than flagging it. Reserve `<!-- TODO(verify): ... -->` strictly for genuine contradictions or missing core results—do **not** emit low-value `TODO(verify)` items for unrecorded `nvcc`/driver versions, `--ptxas-options=-v` logs, single-run vs. average confirmations, or unlogged GPU SKU specs.
  5. **Takeaways and failure modes**: Negative baselines, bottlenecks, numerical/geometric artifacts, and transferable engineering lessons.

### Vault assets and LaTeX math rules

- **Asset directory**: Copy selected figures/renders from `../SFU_Fall_2026/` into `<course_dir>/assets/<note_basename>/` using descriptive lowercase `snake_case` filenames (never move or modify source files in `SFU_Fall_2026/`, and never copy `.pt`/`.safetensors` weights or `.obj`/`.ply` meshes).
- **PDF figure conversion**: If a source report stores plots as `.pdf` (such as `report_latex/figures/*.pdf`), convert the copied file inside `<course_dir>/assets/<note_basename>/` to `.svg` or high-resolution `.png` so Obsidian and web browsers render it inline.
- **Image syntax**: Reference vault images using standard relative Markdown syntax (`![Descriptive alt text](assets/<note_basename>/figure_name.png)`) rather than `![[wikilink.png]]` so notes remain portable across Obsidian, terminal viewers, and Agent 2.
- **Math syntax**: Use `$...$` for inline math and blank-line-delimited `$$...$$` blocks for display math. Expand any custom LaTeX `.tex` preamble macros (`\newcommand`) into standard LaTeX/KaTeX commands (`\mathbb{R}`, `\operatorname{...}`, `\mathbf{1}`, `\frac`, `\top`).
