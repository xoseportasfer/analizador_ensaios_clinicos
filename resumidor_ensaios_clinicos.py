import os
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_core.output_parsers import JsonOutputParser

# 1. Esquema de Extracción Científica
class EnsayoClinico(BaseModel):
    farmaco_estudiado: str = Field(..., description="Nombre del principio activo o molécula investigada.")
    fase_ensayo: str = Field(
        ..., 
        description="Fase clínica del estudio.",
        enum=["I", "II", "III", "IV", "Preclínico"]
    )
    tamano_muestra: int = Field(..., description="Número total de participantes (N) en el estudio.")
    resultado_principal: str = Field(
        ..., 
        description="Efecto del fármaco frente al objetivo primario.",
        enum=["Positivo", "Neutro", "Negativo"]
    )
    conclusión_tecnica: str = Field(..., description="Breve síntesis de los hallazgos en máximo 15 palabras.")

# 2. Configuración del LLM
llm = ChatOllama(model="mistral", temperature=0) # Temperatura 0 para máxima fidelidad técnica
parser = JsonOutputParser(pydantic_object=EnsayoClinico)

# 3. Prompt Especializado en Medicina Basada en Evidencia
tagging_prompt = ChatPromptTemplate.from_template(
    """
    Actúa como un experto en bioestadística y oncología clínica. 
    Analiza el resumen del ensayo clínico y extrae los parámetros solicitados.
    Presta especial atención al valor 'p' y a los intervalos de confianza para determinar si el resultado fue positivo.

    {format_instructions}
    
    Resumen del Artículo:
    {input}
    
    Respuesta (JSON):
    """
)

# 4. Matriz de Ensayos Clínicos (Casos Complejos)
ensayos_data = [
    "Estudio aleatorizado de fase III para evaluar la eficacia de 'Lumidox' en pacientes con carcinoma renal. "
    "Participaron un total de 450 sujetos divididos en dos brazos de tratamiento. "
    "El grupo experimental mostró una supervivencia libre de progresión de 14 meses frente a los 9 meses del placebo. "
    "Con un valor p de 0.001, los resultados demuestran una mejora estadísticamente significativa en el objetivo primario.",

    "Investigación preliminar de fase I sobre la seguridad de la nueva molécula 'BXT-202' en voluntarios sanos. "
    "Se reclutaron 24 personas para monitorizar la toxicidad y farmacocinética. "
    "Aunque el fármaco fue bien tolerado, no se observaron cambios significativos en los biomarcadores diana. "
    "Se concluye que se necesitan dosis más elevadas para ver efectos biológicos relevantes.",

    "Ensayo clínico doble ciego fase II sobre el uso de 'Glicozin' para la diabetes tipo 2. "
    "Se analizó una cohorte de 120 pacientes durante un periodo de 24 semanas. "
    "Los niveles de hemoglobina glicosilada (HbA1c) no mostraron una reducción superior a la metformina convencional. "
    "El estudio no alcanzó el objetivo de superioridad establecido inicialmente, reportando una eficacia similar.",

    "Fase III confirmatoria para el anticuerpo monoclonal 'Zentiva' en cáncer de pulmón microcítico. "
    "El estudio (N=890) fue interrumpido prematuramente por el comité de seguridad. "
    "Se detectó un incremento de efectos adversos de grado 4 que superaban ampliamente los beneficios terapéuticos. "
    "Los datos finales confirman que el tratamiento no es seguro ni eficaz para esta indicación específica."
]

# 5. Pipeline y Ejecución
prompt_final = tagging_prompt.partial(format_instructions=parser.get_format_instructions())
tagging_chain = prompt_final | llm | parser

print(f"--- Extrayendo Evidencia Científica de {len(ensayos_data)} Ensayos ---\n")

for i, texto in enumerate(ensayos_data, 1):
    try:
        resultado = tagging_chain.invoke({"input": texto})
        print(f"🧬 ENSAYO #{i}:")
        print(f"   - Fármaco: {resultado.get('farmaco_estudiado')}")
        print(f"   - Fase:    {resultado.get('fase_ensayo')} (N={resultado.get('tamano_muestra')})")
        print(f"   - Resultado: {resultado.get('resultado_principal')}")
        print(f"   - Conclusión: {resultado.get('conclusión_tecnica')}")
        print("-" * 60)
    except Exception as e:
        print(f"❌ Error en Ensayo #{i}: {e}")