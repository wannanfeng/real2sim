# Ten-episode calibration

Use FUSION.md in the project and the [controlled experiment guide](experiments.md). Call python pipeline.py study plan --example --shots 1 to inspect the single-expert configuration. Use --shots 1 2 3 to share the three independent reconstructions across nested budgets. Only K greater than one has a separate master. Verify all requested models are frozen before any test. In the portable package, python pipeline.py study archive re-scores both the standalone and combined validation. Use --legacy for the earlier pilot.
