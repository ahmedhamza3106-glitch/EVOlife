# briefs/ — handoff channel

This folder carries **Design Briefs** from the Claude App (Strategic Architect)
to the VS Code Planner (Claude Code). Briefs describe *what* and *why*; the
Planner decides *which files* and *how*.

## Flow
1. The architect writes a new brief `briefs/BRIEF-NNN-short-name.md`
   (next number, e.g. `BRIEF-001-patchy-food.md`) using [TEMPLATE.md](TEMPLATE.md),
   with `Status: draft`, and opens a pull request.
2. The user merges the pull request, then runs `git pull` in VS Code.
3. The user tells the Planner: **"read the latest brief"**.
4. The Planner reads the highest-numbered brief, sets `Status: in-progress`,
   writes the spec and hands it to the coder subagent.
5. When the work is finished and tested, the Planner sets `Status: done` and
   fills the "Planner notes" section.

Rules: one brief per feature or experiment; never reuse a number; briefs contain
no code.

## بالعربي البسيط
المجلد ده زي "صندوق البريد" بين Claude في التطبيق (المهندس اللي بيخطط) و Claude في VS Code (اللي بينفذ).
1. Claude في التطبيق بيكتب ملف جديد اسمه `BRIEF-رقم-اسم.md` ويفتح pull request.
2. انت تعمل merge، وبعدها في VS Code تكتب `git pull`.
3. تقول للـ Planner: "read the latest brief".
4. الـ Planner بيقرا آخر ملف، بيغير حالته لـ in-progress، وبينفذ.
5. لما يخلص ويختبر، بيغير الحالة لـ done.
