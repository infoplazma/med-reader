MAIN_EXAMPLES = {
    "src_dir": "../../data/books/en_ext",
    "sources": [
        {"pdf_path": "current_diagnosis_and_treatment_pediatrics.pdf",
         "samples": {
             23: ["The Newborn Infant", "THE NEONATAL HISTORY", "ASSESSMENT OF GROWTH", "& GESTATIONAL AGE"],
             27: ["EXAMINATION IN THE NURSERY"],
             29: ["CARE OF THE WELL NEONATE", "FEEDING THE WELL NEONATE"],
             30: ["EARLY DISCHARGE OF THE NEWBORN INFANT", "CIRCUMCISION", "HEARING SCREENING"],
             62: ["THE LATE PRETERM INFANT"],
             815: ["BRACHIAL PLEXUS LESIONS", ]
         },
         "contents": {
             "start": {5: ["Contents"]},  # Начальная страница заглавия и блок начала на странице
             "end": {11: ["1269"]},
             # Последняя страница заглавия и блок окончания заглавия на странице
             "header": {5: ["Contents"]},  # Опционно, обозначается заглавие добавлением is_header
             "negative_examples": [60, 24, 817]  # Негативные примеры для классификатора
         }
         },
        {"pdf_path": "Illustrated-Textbook-of-Paediatrics-6th-ed.pdf",
         "samples": {
             14: ["Paediatrics and child health", "The child and young person’s", "world", "David’s asthma attack"],
             18: ["Air quality", "National and international environment"],
             84: ["Care of the ill child and young person", "Medical care",
                  "Urgent and emergency care", "Hospital admission rates"],
             93: ["End-of-life care", "Caring for staff", "Ethics", "Consent"],
             95: ["Acute lymphatic leukaemia, truth telling and stopping treatment", "Issues of quality of life"],
             96: ["Research", "Practical difficulties in conducting", "research in children and young people",
                  "Why is research so important?", "Acknowledgements"],
             98: ["Paediatric emergencies"],
             103: ["Airway obstruction", "Breathing – respiratory failure", "Assessment", "Supportive therapy"],
             126: ["Maltreatment of children and young people", "Adverse effects of maltreatment"],
             138: ["Genetics"],
             139: ["Chromosomal abnormalities", "Disorders of chromosome number", ],
             336: ["Cardiac disorders", "Epidemiology"],
         },
         "contents": {
             "start": {5: ["C", "ontents"]},  # Начальная страница заглавия и блок начала на странице
             "end": {5: ["567"]},
             # Последняя страница заглавия и блок окончания заглавия на странице
             "header": {5: ["Contents"]},  # Опционно, обозначается заглавие добавлением is_header
             "negative_examples": [100]  # Негативные примеры для классификатора
         }
         },
        {"pdf_path": "2022, CURRENT Medical Diagnosis and Treatment- Original.pdf",
         "samples": {
             21: ["Disease Prevention &", "Health Promotion",
                  "GENERAL APPROACH TO THE PATIENT"],
             22: ["HEALTH MAINTENANCE & DISEASE", "PREVENTION"],
             23: ["PREVENTION OF INFECTIOUS DISEASES"],
             24: ["PREVENTION OF CARDIOVASCULAR DISEASE"],
             29: ["PREVENTION OF OSTEOPOROSIS", "PREVENTION OF PHYSICAL INACTIVITY"],
             35: ["Common Symptoms", "COUGH"],
             40: ["HEMOPTYSIS"],
             792: ["CERVICAL POLYPS", "PELVIC PAIN"],
             798: ["CONTRACEPTION & FAMILY PLANNING"],
             1074: ["Psychiatric Disorders", "COMMON PSYCHIATRIC DISORDERS", "ADJUSTMENT DISORDERS"],
             1089: ["SCHIZOPHRENIA SPECTRUM DISORDERS"],
             1111: ["ATTENTION-DEFICIT/HYPERACTIVITY", "DISORDER"]
         },
         "contents": {
             "start": {5: ["Contents"]},  # Начальная страница заглавия и блок начала на странице
             "end": {6: ["Index"]},
             # Последняя страница заглавия и блок окончания заглавия на странице
             "header": {5: ["Contents"]},  # Опционно, обозначается заглавие добавлением is_header
             "negative_examples": [127]  # Негативные примеры для классификатора
         }
         },
        {"pdf_path": "Oxford-Handbook-of-Pediatrics.pdf",
         "samples": {
             59: ["Introduction", "Descriptions in populations"],
             74: ["Past health history"],
             68: ["Clinical assessment"],
             75: ["Symptom review"],
             95: ["The ABC of high dependency"],
             109: ["Cyanosis: assessment"],
             275: ["Common presentations", "Cyanosis", "Heart failure"],
             283: ["Ventricular septal defect", "Persistent ductus arteriosus"]
         },
         "contents": {
             "start": {12: ["Contents"]},  # Начальная страница заглавия и блок начала на странице
             "end": {13: ["Index"]},
             # Последняя страница заглавия и блок окончания заглавия на странице
             "header": {5: ["Contents"]},  # Опционно, обозначается заглавие добавлением is_header
             "negative_examples": [127]  # Негативные примеры для классификатора
         }
         },
        {"pdf_path": "Guide-to-Common-Childhood-Infections-2023_Final-Approved.pdf",
         "samples": {
             6: ["Campylobacter*", "Chickenpox (Varicella)*", "Common Cold/Croup"],
             13: ["Mumps*", "Norovirus", "Otitis media (Ear Infection)", "Pink eye (Conjunctivitis)"],
             14: ["Pinworm", "Ringworm"],
             15: ["Rotavirus", "Rubella (German Measles) *", "Salmonella*"],
         },
         "contents": {
             "start": {2: ["Table of Contents"]},  # Начальная страница заглавия и блок начала на странице
             "end": {2: [
                 "Contact Us ........................................................................................................................................................... 19"]},
             # Последняя страница заглавия и блок окончания заглавия на странице
             "header": {2: ["Table of Contents"]},  # Опционно, обозначается заглавие добавлением is_header
             "negative_examples": [1, ]  # Негативные примеры для классификатора
         }
         },
        {"pdf_path": "Manual_of_childhood_infections.pdf",
         "samples": {
             34: ["Antibiotics and resistance", "Basic principles in the use", "of antibiotics"],
             37: ["Antibiotic resistance", "Useful deﬁ nitions", "Predictable and variable sensitivity"],
             41: ["Antifungal drugs", "Introduction", "Fungal classiﬁ cation"],
             43: ["Fungicidal versus fungistatic action", "Spectrum of action and dosing",
                  "Lipid-associated amphotericin B", "preparations", "Pharmacology"],
             44: ["Efﬁ cacy", "Toxicity", "5-Fluorocytosine"],
             45: ["Pharmacology", "Efﬁ cacy", "Toxicity", "Fluconazole", "Pharmacology"],
             325: ["Clinical presentation and differential", "diagnosis",
                   "History", "Prodromal symptoms", "Evolution of the rash"],
             326: ["Associated symptoms", "Exposure to infections", "Foreign travel"],
             327: ["Time of year", "Drug history", "Examination", "Nature of the rash", "Rash distribution"],
             46: ["Toxicity", "Itraconazole", "Pharmacology", "Efﬁ cacy"],
             47: ["Toxicity", "Voriconazole", "Pharmacology", "Efﬁ cacy", ],
         },
         "contents": {
             "start": {10: ["Contents"]},  # Начальная страница заглавия и блок начала на странице
             "end": {14: ["118 Yersiniosis"]},  # Последняя страница заглавия и блок окончания заглавия на странице
             "header": {10: ["Contents"]},  # Опционно, обозначается заглавие добавлением is_header
             "negative_examples": list(range(15, 55))  # Негативные примеры для классификатора
         }
         },
        {"pdf_path": "Easy Paediatrics.pdf",
         "samples": {
             55: ["4 Neonatology", "Pregnancy"],
             58: ["Fetal Medicine"],
             60: ["Congenital Infections"],
             64: ["Delivery", "Normal Newborn"],
             68: ["NEONATAL DEFINITIONS AND STATISTICS", "Intrapartum and Postnatal Infections"],
             185: ["10\tGastroenterology", "Gastro-oesophageal reflux"],
             195: ["PEPTIC ULCER disease (pud)"],
             205: ["11\tNutrition", "Infant feeding"],
         },
         "contents": {
             "start": {6: ["Contents"]},  # Начальная страница заглавия и блок начала на странице
             "end": {7: ["489"]},  # Последняя страница заглавия и блок окончания заглавия на странице
             "header": {6: ["Contents"]},  # Опционно, обозначается заглавие добавлением is_header
             "negative_examples": list(range(8, 20))  # Негативные примеры для классификатора
         }
         },
        {"pdf_path": "Paediatrics-and-Child-Health.pdf",
         "samples": {
             10: ["About children"],
             11: ["Physical growth", "Growth vs. development",
                  "Factors that affect growth",
                  "Growth in infancy", "Growth in the preschool and school years",
                  "Growth in adolescence", "Catch-up growth"],
             12: ["Organ growth", "Psychomotor development and", "social interaction", "The baby and preschool child"],
             14: ["The school-age child", "The adolescent", "Nutrition", "Nutritional requirements in infancy"],
             21: ["Ethical issues in paediatrics"],
             22: ["Withdrawal of intensive care", "Consent and parental rights"],
             23: ["Ethical conﬂicts"],
             24: ["History taking and clinical", "examination"],
             53: ["Developmental", "assessment"],
             54: ["Introduction", "Gross motor development"],
             56: ["Fine motor development"],
             57: ["Speech and language development", "Social skills"]

         },
         "contents": {
             "start": {6: ["Contents"]},  # Начальная страница заглавия и блок начала на странице
             "end": {6: ["Index, 411"]},  # Последняя страница заглавия и блок окончания заглавия на странице
             "header": {6: ["Contents"]},  # Опционно, обозначается заглавие добавлением is_header
             "negative_examples": [9, 14, 4]  # Негативные примеры для классификатора
         }
         },
    ]
}

HEADING_SAMPLES = {
    "src_dir": "../../data/books/en_ext",
    "sources": [
        {"pdf_path": "Paediatrics-and-Child-Health.pdf",
         "samples": {
             10: ["About children"],
             11: ["Physical growth", "Growth vs. development",
                  "Factors that affect growth",
                  "Growth in infancy", "Growth in the preschool and school years",
                  "Growth in adolescence", "Catch-up growth"],
             12: ["Organ growth", "Psychomotor development and", "social interaction",
                  "The baby and preschool child", "0–2 months"],
             14: ["5–8 months", "8–18 months", "18 months and beyond", "The school-age child",
                  "The adolescent", "Nutrition", "Nutritional requirements in infancy"],
             21: ["Homelessness", "Family structure", "Ethnic minorities and immigrants",
                  "Ethical issues in paediatrics", "Sanctity of life", "Omission vs. commission"],
             22: ["Quality of life", "Withdrawal of intensive care", "Consent and parental rights"],
             23: ["Ethical conﬂicts"],
             53: ["Developmental", "assessment"],
             54: ["Introduction", "Gross motor development"]

         }
         },
        {"pdf_path": "Easy Paediatrics.pdf",
         "samples": {
             55: ["4 Neonatology", "Pregnancy", "ANTENATAL SCREENING AND DIAGNOSIS"],
             58: ["Fetal blood sampling", "Fetal Medicine", "FETAL THERAPY", "indication",
                  "HIGH-RISK PREGNANCIES", "MULTIPLE PREGNANCY"],
             60: ["MATERNAL DISEASES ASSOCIATED WITH MALFORMATIONS AND", "NEONATAL DISORDERS",
                  "Congenital Infections"],
             62: ["Clinical features", "TOXOPLASMOSIS", "CONGENITAL RUBELLA"],
             63: ["VARICELLA", "PARVOVIRUS B19", "LISTERIA MONOCYTOGENES", "Clinical features", "Treatment"],
             64: ["Delivery", "RESUSCITATION", "Basic resuscitation", "Advanced resuscitation",
                  "Normal Newborn", "NEONATAL EXAMINATION"],
             67: ["NERVE INJURIES", "Erb’s palsy", "Facial nerve palsy", "Management", "MUSCLE INJURIES",
                  "Sternomastoid tumour", "BONE INJURIES", "Clavicle fracture"],
             195: ["CHRONIC DIARRHOEA", "Investigations", "Management", "GIARDIASIS", "PEPTIC ULCER disease (pud)"],
             198: ["ULCERATIVE COLITIS", "Differential diagnosis", "Clinical features",
                   "Investigations", "Management options"],
         }
         },
    ]
}
