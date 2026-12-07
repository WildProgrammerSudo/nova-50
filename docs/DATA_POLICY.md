# Training data policy

NOVA-50 does not bundle training corpora. Before using a dataset, record:

- source name, canonical URL and acquisition date;
- license and whether commercial use, modification and redistribution are allowed;
- language and estimated Persian/English proportions;
- preprocessing, deduplication and filtering steps;
- personally identifying or sensitive data handling;
- source-specific attribution and deletion requirements.

Prefer permissively licensed, documented sources and user-created/synthetic examples with clear provenance. Do not assume publicly accessible text is licensed for model training. Keep raw data out of Git; commit only manifests and scripts. Audit teacher-model terms before distillation and separately document resulting weight restrictions.
