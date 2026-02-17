# Document Processing Pipeline

## 1. Raw Data Ingestion (`/pdfs`)
- Place all incoming documents here.
- This directory acts as the **Single Source of Truth**.
- **No manual editing** should occur within this folder to ensure data integrity.

## 2. Sanitization & Cleaning (`/clean_pdfs`)
The scripts process the raw files to extract text while maintaining logical flow.

**Key actions include:**
- Removing non-text elements (images, tables, metadata).
- Correcting encoding issues (OCR errors or special characters).
- Normalizing whitespace and line breaks for consistent parsing.

## 3. Processing & Labeling (`/processed`)
The final stage transforms cleaned text into structured data.

**Output:**
- A `.txt` file where narratives are identified and tagged.

**Format requirements:**
- **Structure:** Each story is isolated.
- **Metadata:** Labels are applied (e.g., `[STORY_START]`, `[CATEGORY: DRAMA]`, `[ID: 001]`).
- **Format:** Optimized for Natural Language Processing (NLP).
