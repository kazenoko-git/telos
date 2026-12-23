# Publication audit

35 suite reports verified against 15,735 task outcomes.
All five models contain identical task-ID sets within each suite.

## Master-summary discrepancies

```json
[
  {
    "model": "ternary_bonsai_4b",
    "suite": "humaneval",
    "field": "pass_at_1_pct",
    "summary": 73.78,
    "detailed_report": 71.95
  },
  {
    "model": "ternary_bonsai_4b",
    "suite": "humaneval",
    "field": "ast_validity_pct",
    "summary": 100.0,
    "detailed_report": 89.02
  },
  {
    "model": "ternary_bonsai_4b",
    "suite": "humaneval",
    "field": "execution_outcomes",
    "summary": {
      "PASSED": 121,
      "FAILED_ASSERTION": 43
    },
    "detailed_report": {
      "PASSED": 118,
      "FAILED_ASSERTION": 22,
      "SYNTAX_ERROR": 18,
      "TIMEOUT": 0,
      "RUNTIME_EXCEPTION": 6,
      "MEMORY_EXCEEDED": 0
    }
  },
  {
    "model": "ternary_bonsai_4b",
    "suite": "cyber",
    "field": "execution_outcomes",
    "summary": {
      "PASSED": 8,
      "FAILED_ASSERTION": 42
    },
    "detailed_report": {
      "PASSED": 8,
      "FAILED_ASSERTION": 42,
      "SYNTAX_ERROR": 0,
      "TIMEOUT": 0,
      "RUNTIME_EXCEPTION": 0,
      "MEMORY_EXCEEDED": 0
    }
  },
  {
    "model": "ternary_bonsai_4b",
    "suite": "gpqa_diamond",
    "field": "pass_at_1_pct",
    "summary": 32.32,
    "detailed_report": 26.77
  },
  {
    "model": "ternary_bonsai_4b",
    "suite": "gpqa_diamond",
    "field": "execution_outcomes",
    "summary": {
      "PASSED": 64,
      "FAILED_ASSERTION": 134
    },
    "detailed_report": {
      "PASSED": 53,
      "FAILED_ASSERTION": 145,
      "SYNTAX_ERROR": 0,
      "TIMEOUT": 0,
      "RUNTIME_EXCEPTION": 0,
      "MEMORY_EXCEEDED": 0
    }
  },
  {
    "model": "ternary_bonsai_4b",
    "suite": "mmlu_science",
    "field": "pass_at_1_pct",
    "summary": 63.75,
    "detailed_report": 62.55
  },
  {
    "model": "ternary_bonsai_4b",
    "suite": "mmlu_science",
    "field": "execution_outcomes",
    "summary": {
      "PASSED": 531,
      "FAILED_ASSERTION": 302
    },
    "detailed_report": {
      "PASSED": 521,
      "FAILED_ASSERTION": 312,
      "SYNTAX_ERROR": 0,
      "TIMEOUT": 0,
      "RUNTIME_EXCEPTION": 0,
      "MEMORY_EXCEEDED": 0
    }
  },
  {
    "model": "ternary_bonsai_4b",
    "suite": "competition_math",
    "field": "pass_at_1_pct",
    "summary": 58.14,
    "detailed_report": 56.71
  },
  {
    "model": "ternary_bonsai_4b",
    "suite": "competition_math",
    "field": "execution_outcomes",
    "summary": {
      "PASSED": 407,
      "FAILED_ASSERTION": 293
    },
    "detailed_report": {
      "PASSED": 397,
      "FAILED_ASSERTION": 303,
      "SYNTAX_ERROR": 0,
      "TIMEOUT": 0,
      "RUNTIME_EXCEPTION": 0,
      "MEMORY_EXCEEDED": 0
    }
  },
  {
    "model": "ternary_bonsai_4b",
    "suite": "arc",
    "field": "pass_at_1_pct",
    "summary": 55.38,
    "detailed_report": 54.61
  },
  {
    "model": "ternary_bonsai_4b",
    "suite": "arc",
    "field": "execution_outcomes",
    "summary": {
      "PASSED": 649,
      "FAILED_ASSERTION": 523
    },
    "detailed_report": {
      "PASSED": 640,
      "FAILED_ASSERTION": 532,
      "SYNTAX_ERROR": 0,
      "TIMEOUT": 0,
      "RUNTIME_EXCEPTION": 0,
      "MEMORY_EXCEEDED": 0
    }
  },
  {
    "model": "gemma4_e4b",
    "suite": "humaneval",
    "field": "ast_validity_pct",
    "summary": 100.0,
    "detailed_report": 96.34
  },
  {
    "model": "gemma4_e4b",
    "suite": "humaneval",
    "field": "execution_outcomes",
    "summary": {
      "PASSED": 135,
      "FAILED_ASSERTION": 29
    },
    "detailed_report": {
      "PASSED": 135,
      "FAILED_ASSERTION": 20,
      "SYNTAX_ERROR": 6,
      "TIMEOUT": 1,
      "RUNTIME_EXCEPTION": 2,
      "MEMORY_EXCEEDED": 0
    }
  },
  {
    "model": "gemma4_e4b",
    "suite": "cyber",
    "field": "execution_outcomes",
    "summary": {
      "PASSED": 28,
      "FAILED_ASSERTION": 22
    },
    "detailed_report": {
      "PASSED": 28,
      "FAILED_ASSERTION": 22,
      "SYNTAX_ERROR": 0,
      "TIMEOUT": 0,
      "RUNTIME_EXCEPTION": 0,
      "MEMORY_EXCEEDED": 0
    }
  },
  {
    "model": "gemma4_e4b",
    "suite": "gpqa_diamond",
    "field": "execution_outcomes",
    "summary": {
      "PASSED": 87,
      "FAILED_ASSERTION": 111
    },
    "detailed_report": {
      "PASSED": 87,
      "FAILED_ASSERTION": 111,
      "SYNTAX_ERROR": 0,
      "TIMEOUT": 0,
      "RUNTIME_EXCEPTION": 0,
      "MEMORY_EXCEEDED": 0
    }
  },
  {
    "model": "gemma4_e4b",
    "suite": "mmlu_science",
    "field": "execution_outcomes",
    "summary": {
      "PASSED": 488,
      "FAILED_ASSERTION": 345
    },
    "detailed_report": {
      "PASSED": 488,
      "FAILED_ASSERTION": 345,
      "SYNTAX_ERROR": 0,
      "TIMEOUT": 0,
      "RUNTIME_EXCEPTION": 0,
      "MEMORY_EXCEEDED": 0
    }
  },
  {
    "model": "gemma4_e4b",
    "suite": "competition_math",
    "field": "execution_outcomes",
    "summary": {
      "PASSED": 470,
      "FAILED_ASSERTION": 230
    },
    "detailed_report": {
      "PASSED": 470,
      "FAILED_ASSERTION": 230,
      "SYNTAX_ERROR": 0,
      "TIMEOUT": 0,
      "RUNTIME_EXCEPTION": 0,
      "MEMORY_EXCEEDED": 0
    }
  },
  {
    "model": "gemma4_e4b",
    "suite": "arc",
    "field": "execution_outcomes",
    "summary": {
      "PASSED": 782,
      "FAILED_ASSERTION": 390
    },
    "detailed_report": {
      "PASSED": 782,
      "FAILED_ASSERTION": 390,
      "SYNTAX_ERROR": 0,
      "TIMEOUT": 0,
      "RUNTIME_EXCEPTION": 0,
      "MEMORY_EXCEEDED": 0
    }
  }
]
```

## Release status

Ready for editorial review as a qualified archive comparison. Not ready for an unqualified pass@1 leaderboard.
No original logs or existing site files were changed. No models were run and nothing was deployed.
