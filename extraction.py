from pypdf import PdfReader
import re
import os

PAGE_SEPARATOR = "PAGE_BREAK"

def extract_text_pdf(pdf_path, separator):
    text = ""
    try:
        reader = PdfReader(pdf_path)
        num_pages = len(reader.pages)

        for i, page in enumerate(reader.pages):
            text += page.extract_text() + " "

            if separator and i < num_pages - 1:
                text += f" {PAGE_SEPARATOR} "

    except Exception as e:

        print(f"Error reading '{pdf_path}': {e}")
        return ""
    return text

MONTHS_PATTERN = r'(JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER)'

def clean_story(story):
    clean = re.sub(r'(\w)-\s*\n\s*(\w)', r'\1\2', story)
    clean = re.sub(r'\n', ' ', clean)
    clean = re.sub(r'([.,!?;:"]\')', r' \1 ', clean)
    clean = re.sub(r'([\"\'])', r' \1 ', clean)
    clean = re.sub(r'([.,!?;:])', r' \1 ', clean)
    clean = re.sub(r'\s+', ' ', clean).strip()
    clean = re.sub(r'\s+\d{1,4}\s+', ' ', clean)
    return clean

def regex_365(story_365_text):
    clean_365 = clean_story(story_365_text)
    SEPARATOR_PATTERN_365 = r'(' + MONTHS_PATTERN + r'\s*\d{1,2}\s*:\s*.*)'
    segments = re.split(SEPARATOR_PATTERN_365, clean_365, flags=re.IGNORECASE)

    processed_stories = []
    for i in range(1, len(segments), 2):
        if i + 1 < len(segments):
            header_raw = segments[i].strip()
            story_content = segments[i+1].strip()

            if story_content:
                processed_stories.append({
                    "header_raw": header_raw,
                    "content_final": story_content,

                    "tokenized_content_placeholder": f"<S> {story_content} </S>"
                })
    return processed_stories

TITLE_CORE_PATTERN = r'(MICKEY MOUSE CLUBHOUSE\s*.*?)'

def regex_disney(story_disney_text):
    clean_disney = clean_story(story_disney_text)
    pattern = r'\s*' + re.escape(PAGE_SEPARATOR) + r'\s*'
    segments = re.split(pattern, clean_disney)

    processed_stories = []
    current_title = "Disney_Default_Story"

    for i, story_content in enumerate(segments):
        content = story_content.strip()
        if not content:
            continue

        title_match = re.search(TITLE_CORE_PATTERN, content, flags=re.IGNORECASE)

        if title_match:
            full_header = title_match.group(0).strip()
            current_title = re.sub(r'MICKEY MOUSE CLUBHOUSE\s*', '', full_header, flags=re.IGNORECASE).strip()
            content_final = content.replace(full_header, '').strip()
        else:
            content_final = content

        processed_stories.append({
            "header_raw": current_title,
            "content_final": content_final,

            "tokenized_content_placeholder": f"<S> {content_final} </S>"
        })
    return processed_stories


output_dir = r"/mnt/c/Users/flori/Desktop/Storymaker/data/clean_pdfs"




def save_and_merge(stories_365, stories_disney, output_dir):
    all_stories = stories_365 + stories_disney
    final_text = []



    for story in all_stories:
        final_text.append(story["tokenized_content_placeholder"])




    merged_output_path = r"/mnt/c/Users/flori/Desktop/Storymaker/data/clean_pdfs/final_stories.txt"


    parent_dir = os.path.dirname(merged_output_path)
    os.makedirs(parent_dir, exist_ok=True)

    with open(merged_output_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(final_text))


    print("Processing completed.")
    print(f"Unified corpus saved to: {merged_output_path}")

    return final_text

def main_processor(path_365, path_disney):
    story_365_raw = extract_text_pdf(path_365, separator=False)
    story_disney_raw = extract_text_pdf(path_disney, separator=True)

    stories_365_labeled = regex_365(story_365_raw)
    stories_disney_labeled = regex_disney(story_disney_raw)

    save_and_merge(stories_365_labeled, stories_disney_labeled, output_dir)




if __name__ == "__main__":

    PATH_365 = r"/mnt/c/Users/flori/Desktop/Storymaker/data/pdfs/365_stories.pdf"
    PATH_DISNEY = r"/mnt/c/Users/flori/Desktop/Storymaker/data/pdfs/disney_junior_stories.pdf"

    main_processor(PATH_365, PATH_DISNEY)
