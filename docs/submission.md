# Course submission and GitHub publishing

## Mapping to the assignment

The supplied CSCI 596 final-project handout offers Programming and Proposal options. This repository follows the **Programming** option: an implemented program related to molecular dynamics, scientific computing, data analysis, and scientific visualization. The handout's proposal-specific headings are not additional requirements for this option.

| Assignment item | Repository support | Action remaining outside this source package |
|---|---|---|
| A program related to a course subject | Installable `mdsampling` package, CLI, original MD generator, sampling algorithms, and visualization | Review the implementation and explain it in your own words. |
| A GitHub repository containing the final project | Source, sample inputs, figures, measured comparisons, documentation, tests, and workflow configuration | Upload to a repository in your GitHub account. |
| Brief informal presentation using only the preliminary repository | Illustrated README and [one-minute walkthrough](presentation.md) | Present in class on November 30 or December 2, 2026. |
| Submit the GitHub repository URL | Reproduction instructions and project overview are ready | Submit your actual URL to Brightspace by Friday, December 11, 2026. |
| Topic discussion and agreement with the instructor | Course relevance is explained in the README | The handout lists November 20, 2026 as the topic-discussion deadline; instructor agreement is not established by this repository. |

For a team submission, the handout asks each team member to submit the identical repository URL individually. No team members or instructor approval have been invented here. The handout does not specify a timezone for the deadline.

## Publish with GitHub

This package provides local repository contents. It does not create a hosted GitHub repository or submit anything to Brightspace.

1. Sign in to GitHub and create an empty repository named `adaptive-md-sampling` (or your preferred name). Choose visibility appropriate for your course and share access as required. Leave the README, license, and `.gitignore` initialization options unchecked because those files are already included.
2. Open a terminal in this project's root folder. If it is not already an independent Git repository, initialize it. If using the delivered local repository folder, `git init` is harmless.

```bash
git init -b main
git add .
git commit -m "Add adaptive MD temporal sampling project"
```

3. Copy the repository's actual HTTPS URL from GitHub. Replace `YOUR_USERNAME` below with your account name; replace the repository name if you chose another one. These are command placeholders, not existing project URLs.

```bash
git remote add origin https://github.com/YOUR_USERNAME/adaptive-md-sampling.git
git push -u origin main
```

If a remote named `origin` already exists, inspect it with `git remote -v` and update it only if needed. GitHub may prompt you to authenticate through your configured credential manager or GitHub CLI. Do not put credentials in source files.

Alternatively, use GitHub's browser upload interface and upload the extracted project contents with their directory structure preserved. The README, source, configuration, and `results/figures/` must remain at their documented relative paths.

## Before submitting your URL

- Open the hosted README and confirm that its figures and animation display correctly.
- Run `python -m unittest discover -s tests -v` and `python scripts/validate_results.py` in an installed environment.
- Optionally run `python scripts/reproduce.py` to reproduce the entire workflow and inspect the refreshed results.
- Check that `.venv`, Python caches, and unrelated local files were not uploaded.
- Check any hosted GitHub Actions run; the included configuration is not evidence that a hosted run has already passed.
- Read the [method](method.md), [report](report.md), and [limitations](limitations.md) so you can explain the code and measured outcomes.
- Review AI-assistance disclosure expectations with the applicable course policy. This project was developed with AI assistance; that fact does not establish instructor approval.
- Submit the actual repository URL to Brightspace and verify that the grader can access it.

The handout itself is not redistributed in this repository. This checklist summarizes the supplied assignment for convenience.
