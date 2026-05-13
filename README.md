# SEC Sentiment Analyzer

![App Screenshot](screenshot.png)

Analiza el sentimiento de archivos SEC (10-K, 10-Q) usando **Qwen/Qwen2-0.5B**  
con el método de **logits zero-shot** del notebook `text_models.ipynb`.

---

## Método (igual que el notebook)

```python
# Del notebook: score()
final_logits = model(input_ids).logits[0, -1]   # último token

# Comparar logit de " positive" vs " negative"
if final_logits[6785] > final_logits[8225]:
    → POSITIVE
else:
    → NEGATIVE
```

La app extiende esto para comparar 4 labels: `positive / negative / neutral / mixed`  
usando softmax sobre sus logits para obtener probabilidades en %.

---

## Instalación

```bash
pip install -r requirements.txt
python app.py
# Abre index.html en el navegador
```

Al primer arranque se descarga `Qwen/Qwen2-0.5B` (~1 GB desde Hugging Face).

---

## Uso

1. Sube un archivo **PDF** o **TXT** (ej. 10-K de Apple de SEC.gov)
2. El backend detecta automáticamente las secciones: Item 1, 1A, 7, 7A, 8…
3. Selecciona la sección que quieres analizar
4. Pulsa **Analizar sentimiento**
5. Ves: sentimiento final + barras de probabilidad + logits brutos

---

## Estructura

```
sec_sentiment/
├── app.py           # Backend Flask + Qwen2-0.5B + detección de secciones
├── index.html       # Frontend
├── requirements.txt
└── README.md
```

## Puerto
El servidor corre en `http://localhost:5001`
