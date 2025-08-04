from transformers import pipeline
from transformers import AutoTokenizer, AutoModelForTokenClassification
from core.utils import custom_print

TEXT = """
    The typical symptoms of airways involvement include fever, pharyngitis, sore throat and cough. In the case of lower 
    respiratory tract infections (LRTIs), i.e., pneumonia and bronchiolitis, children usually have prodromes such as 
    fever and myalgia with worsening cough and dyspnea, and they are unresponsive to antibiotic therapy [8,10,23,24]. 
    Severe respiratory infections, requiring intensive care unit admission or invasive or non-invasive ventilation, 
    are more apparent with HAdV type 7 and 8 and affect up to 15–20% of children with adenoviral LRTIs, mainly young 
    infants and those with underlying conditions [12,24]. Up to 5–9% of severe adenoviral LRTIs have been reported to 
    result in death [24,25]. In the case of pneumonia, the clinical presentation of HAdV is basically similar to that 
    of bacterial infections (high-grade fever, poor general conditions, possible tachypnea or dyspnea, 
    crackles on auscultation) and further investigation is required to ascertain the etiology, as discussed in the 
    following paragraphs.
    """

tokenizer = AutoTokenizer.from_pretrained("d4data/biomedical-ner-all")
model = AutoModelForTokenClassification.from_pretrained("d4data/biomedical-ner-all")

pipe = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple", device=0) # pass device=0 if using gpu
response = pipe(TEXT)
custom_print("response:", response)
labels = model.config.id2label
custom_print("labels:", labels)
