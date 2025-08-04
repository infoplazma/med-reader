import os
import re
import json
from dotenv import load_dotenv
from openai import OpenAI


# Загружаем переменные из .env
load_dotenv()

API_KEY = os.getenv("API_KEY_OPENAI")


def analyze_pdf_structure(headings: list, model: str = "gpt-4-turbo") -> dict:
    """
    Analyzes the structure of a PDF and returns a structured summary.

    :param headings: List of dicts describing the structure of the PDF.
    :param model: Name of the OpenAI model.
    :return: Dict in specified JSON format.
    """

    client = OpenAI(api_key=API_KEY)

    structure_text = json.dumps(headings, ensure_ascii=False, indent=2)

    system_prompt = (
        "You are a medical content analyst. Your examples is to analyze a list of chapter headings or a table of contents "
        "from a book or a document. First, determine whether this text is the table of contents (TOC) of a book or not. "
        "If this is the table of contents, then analyze it as follows: "
        "Determine if the source is medical, specify the field of medicine, extract all major sections/chapters, "
        "and provide a concise summary of the content. "
        "If this is NOT a table of contents, only return a JSON with 'is_contents': false, and do not include any other fields."
    )

    user_prompt = (
        f"Here is the list of headings or possible table of contents from a PDF document:\n{structure_text}\n\n"
        "Based on this, provide a JSON object in the following format:\n"
        "{\n"
        "  \"is_contents\": <true|false>,\n"
        "  // If is_contents is false, do not include any more fields.\n"
        "  // If is_contents is true, also provide:\n"
        "  \"contents\": {\n"
        "    \"is_medical_source\": <true|false>,\n"
        "    \"medicine_field\": <name of the field of medicine>,\n"
        "    \"book_sections\": [<list of all major sections/chapters>],\n"
        "    \"summary\": \"<short summary of the content>\"\n"
        "  }\n"
        "}\n"
        "In book_sections, list all significant sections/chapters, even if they are not named as diseases."
    )

    print(f"Requesting to {model}...")
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.3
    )

    content = response.choices[0].message.content
    if not content or not content.strip():
        raise ValueError("The response from the model is empty.")

    match = re.search(r'\{[\s\S]*\}', content)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to decode JSON:\n{match.group(0)}\nError: {e}")
    else:
        raise ValueError(f"JSON block not found in model response:\n{content}")


if __name__ == "__main__":
    example_input = \
        [
            {
                "heading": "Contents",
                "level": 1,
                "text": "Contributors............................................................................................................. vii Preface..................................................................................................................... xi 1.  History and examination.................................................................................... 1 2.  Development..................................................................................................... 16 3.  Genetics............................................................................................................. 26 4.  Neonatology...................................................................................................... 42 5.  Infectious diseases............................................................................................. 72 6.  Immunodeficiency disorders.............................................................................. 101 7.  Ear, nose and throat.......................................................................................... 112 8.  Respiratory medicine......................................................................................... 127 9.  Cardiology......................................................................................................... 144 10.  Gastroenterology.............................................................................................. 172 11.  Nutrition............................................................................................................ 192 12.  Liver................................................................................................................... 201 13.  Renal medicine.................................................................................................. 220 14.  Endocrinology................................................................................................... 246 15.  Growth and puberty.......................................................................................... 264 16.  Metabolic disorders........................................................................................... 277 17.  Dermatology...................................................................................................... 287 18.  Haematology..................................................................................................... 309 19.  Oncology........................................................................................................... 332 20.  Neurology.......................................................................................................... 354 21.  Neuromuscular disorders.................................................................................. 382 22.  Rheumatological and musculoskeletal disorders.............................................. 390 23.  Ophthalmology................................................................................................. 409 24.  Behavioural problems and psychiatric disorders.............................................. 420 25.  Surgical conditions............................................................................................ 431 26.  Emergencies, accidents and non-accidental injury........................................... 454 27.  The child and the law........................................................................................ 477 28.  Paediatric prescribing and fluid management.................................................. 480 Abbreviations........................................................................................................... 486 Index......................................................................................................................... 489"
            },
            {
                "heading": "Contents",
                "level": 10,
                "text": "vi"
            }
        ]

    result = analyze_pdf_structure(example_input)
    print(json.dumps(result, indent=2, ensure_ascii=False))
