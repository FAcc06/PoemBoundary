# Poem Boundary Identification

This repository contains code and resources for identifying poem boundaries in digitized poetry books using HathiTrust Extracted Features (EF).

## Overview

Poetry collections in digital libraries are usually organized at the volume level, while many computational analyses require individual poems. This project treats poem boundary identification as a five-class page-level classification task.

Each page is classified as:

- `single`: a complete poem on one page
- `start`: the first page of a multi-page poem
- `middle`: an interior page of a multi-page poem
- `end`: the final page of a multi-page poem
- `other`: a page outside a poem span

## Method

The model uses token-frequency and page-level structural features derived from HathiTrust EF, including token counts, line counts, empty-line counts, and beginning-of-line character statistics.

Experiments compare different feature combinations and context windows using Qwen3-8B with supervised fine-tuning.

## Dataset

The experiments use annotated poetry books from the Poets from Historically Underrepresented Groups (PHUG) collection.

## Results

The best-performing configuration combines token-frequency and numeric features with a three-page context window.

- **Macro-F1:** 0.779
- **Accuracy:** 0.799

These results show that lexical, structural, and neighboring-page information can support poem boundary identification without direct full-text access.

## Citation

Citation information will be added after publication.
