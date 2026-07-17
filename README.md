# Poem Boundary Identification

This repository contains code for identifying poem boundaries using HathiTrust Extracted Features.

Pages are classified into five categories: `single`, `start`, `middle`, `end`, and `other`.

The model uses token-frequency and page-level structural features from the PHUG poetry collection. The best configuration achieved a macro-F1 score of **0.779** and an accuracy of **0.799**.
