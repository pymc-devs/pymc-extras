# Contributing to PyMC Extras

The most valuable thing you can do for PyMC Extras is apply it to a problem you care about and share what you find. We welcome good-faith issues and discussions from anyone. Please be mindful of the time and effort you ask of maintainers.

Read the [AI policy](#ai-policy) before posting and the [new contributor policy](#new-contributors-policy) before submitting a pull request.

## Issues and feature requests

- Report bugs and documentation problems in [GitHub Issues](https://github.com/pymc-devs/pymc-extras/issues). For bugs, include a small, runnable example and describe what you expected and what happened. For documentation problems, link to the relevant page or example.
- Use [GitHub Discussions](https://github.com/pymc-devs/pymc-extras/discussions) for usage questions and proposed features or API changes. Explain what you're trying to do and how the change would help. Open a feature request once the scope is clear.

Tell us whether and how the issue affects your own work. Keep the report concise and focus on information maintainers can't easily infer for themselves. Sometimes five lines of code are enough.

### What is worth reporting

PyMC Extras is a home for specialized code that is too narrow for PyMC itself. Some of it is rarely used, and we may prefer to retire it rather than invest in maintaining it.

Even in widely used code, some apparent bugs reflect trade-offs that are hard to navigate. PyMC Extras builds on PyMC and PyTensor, which may reorder floating-point operations for speed at the cost of some precision, or simplify `x / x` to `1` even though `0 / 0` is undefined. Folding constants early simplifies the graph but can prevent later rewrites from stabilizing an expression. Checking and adding guards for narrow corner-cases adds runtime to all models, making the software worse as a whole.

Bug hunts in rarely used code and reports that simply illustrate known trade-offs are unlikely to help unless they reveal wider consequences. More generally, if you have enough context, consider what addressing an issue would cost in performance or code complexity. You may well conclude it's not worth pursuing.

### What belongs here

We are most interested in statistical methods, distributions that are tricky to sample from or test, and specialized fitting methods. Case studies and implementations that cannot be applied generically, for example because they are tied to variables from a toy example, do not belong here. See [What belongs in `pymc-extras`?](https://github.com/pymc-devs/pymc-extras#questions) for the full list. Functionality that proves widely useful may graduate to the main PyMC repository.

## Pull requests

### New contributors policy

Drive-by PRs are not welcome. We accept PRs from new contributors only if they actively use PyMC Extras or PyMC, either directly or through one of the many projects in our ecosystem.

Contributors and maintainers need to agree on whether a change fits the project's direction and which trade-offs are worth making. This coordination often takes more work than writing the patch and requires firsthand experience with PyMC Extras.

Each PR must address a concrete need you encountered. In the issue or PR description, explain what you were trying to do, where you encountered the behavior the PR addresses, and how the change would help. Be ready to explain that connection if reviewers ask. A small experiment or personal project can provide that context.

"I do ML work" and "I use PyMC" are too broad. Even "I have been adapting textbook examples to these libraries" is insufficient for a fix to a specialized routine. Explain which computation in your use case reaches that code, what you observed, and how the fix would help it.

This applies to PRs of any complexity, including for issues labeled `good first issue` or `help wanted`.

Wanting to learn PyMC, pursuing a grant opportunity, or looking to get involved in the project is insufficient motivation for a PR on its own.

### Preparing a pull request

Keep pull requests focused on the problem they address, and reuse existing abstractions and patterns rather than introducing new ones. If a change adds complexity or performance overhead, explain why the trade-off is worth making.

Set up a development environment and install the linting hooks:

```bash
pip install -e ".[dev]"
pre-commit install
```

Run the style checks and the relevant tests before pushing:

```bash
pre-commit run --all-files
pytest tests
```

New test files must be added to the CI matrix in `.github/workflows/test.yml`. The local `check-no-tests-are-ignored` hook, run by `pre-commit`, enforces this. For general PyMC conventions, see the [PyMC Developer Start Guide](https://pymc.readthedocs.io/en/latest/dev_start_guide.html).

## AI policy

### Issues and discussions

You may use AI to help prepare an [issue or feature request](#issues-and-feature-requests). Write discussion and review comments in your own words. If AI output is relevant to a discussion, clearly mark it and explain in your own words why it matters. Be mindful of readers' time.

### Code, pull requests, and reviews

You may use AI tools to help write code you contribute to PyMC Extras. You must understand the changes you submit, write your pull request descriptions in your own words, and answer reviewers' questions yourself.

Each commit must have a human author who takes responsibility for it. Do not add AI authorship attributions such as `Co-authored-by` trailers.

If you cannot approve a pull request, do not review it. Leave a comment if you have something genuine to contribute to the discussion, otherwise move on.

## Enforcement

Maintainers may ask for specifics, close pull requests without review, reject contributions, or block accounts that violate these guidelines.

## Building the documentation

To build the documentation locally, you need to install the necessary
dependencies and then use `make` to build the HTML files.

First, install the package with the optional documentation dependencies:

```bash
pip install ".[docs]"
```

Then, navigate to the `docs` directory and run `make html`:

```bash
cd docs
make html
```

The generated HTML files will be in the `docs/_build/html` directory. You can
open the `index.html` file in that directory to view the documentation.

---

Policy inspired by the [DokuWiki AI Policy](https://github.com/dokuwiki/dokuwiki/blob/master/AI_POLICY.md).
