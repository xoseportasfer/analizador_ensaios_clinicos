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
    # 1. Ensayo Oncológico - Fase III
    "Estudio multicéntrico, aleatorizado y de doble ciego de fase III diseñado para evaluar la eficacia clínica y el perfil de seguridad de 'Nexulon-B' en pacientes con adenocarcinoma pancreático metastásico. "
    "El reclutamiento se llevó a cabo en 45 centros hospitalarios de Europa y América del Norte durante un periodo de tres años. "
    "Se inscribieron un total de 750 participantes que cumplían con los criterios de inclusión de no haber recibido quimioterapia previa para enfermedad avanzada. "
    "Los pacientes fueron asignados aleatoriamente en una proporción 1:1 para recibir Nexulon-B en combinación con gemcitabina o un placebo con gemcitabina. "
    "El objetivo primario del estudio fue la supervivencia global (OS), definida como el tiempo desde la aleatorización hasta la muerte por cualquier causa. "
    "Los objetivos secundarios incluyeron la tasa de respuesta objetiva, la supervivencia libre de progresión (PFS) y la evaluación de la calidad de vida mediante cuestionarios validados. "
    "Se realizaron análisis de seguridad periódicos por un comité independiente para monitorizar eventos adversos de grado 3 y 4. "
    "Los resultados finales revelaron una mediana de supervivencia global de 18.2 meses en el grupo de Nexulon-B frente a 12.1 meses en el brazo de control. "
    "El hazard ratio (HR) fue de 0.68 con un intervalo de confianza del 95% de 0.55 a 0.82. "
    "El valor p resultante fue de 0.0004, lo que indica una significación estadística robusta. "
    "En cuanto a la PFS, los pacientes tratados con la nueva molécula mostraron una reducción del 40% en el riesgo de progresión de la enfermedad. "
    "La tasa de respuesta objetiva aumentó del 15% al 32% con la adición del fármaco experimental. "
    "Los efectos adversos más comunes fueron neutropenia y fatiga, manejables mediante ajuste de dosis. "
    "No se observaron muertes relacionadas directamente con la toxicidad del fármaco en el grupo experimental. "
    "Se concluye que Nexulon-B ofrece una ventaja terapéutica sustancial en esta población de pacientes. "
    "Este estudio sienta las bases para una nueva línea de tratamiento estándar en oncología digestiva. "
    "Los datos genómicos sugieren que los pacientes con la mutación KRAS wild-type se benefician aún más del tratamiento. "
    "Se planean análisis de subgrupos adicionales para refinar los biomarcadores de respuesta. "
    "La aprobación regulatoria se solicitará de forma inmediata basándose en estos hallazgos. "
    "El impacto en la práctica clínica diaria se prevé significativo tras la publicación de estos resultados. "
    "Agradecemos a todos los pacientes y familias que hicieron posible esta investigación. " * 5,

    # 2. Ensayo Cardiovascular - Fase II (Neutro)
    "Investigación clínica de fase II, prospectiva y controlada para investigar el potencial de 'Cardiomend' en la regeneración de tejido miocárdico post-infarto. "
    "El estudio contó con la participación voluntaria de 185 individuos que sufrieron un infarto agudo de miocardio en los últimos 30 días. "
    "Se utilizó resonancia magnética cardiaca para medir la fracción de eyección del ventrículo izquierdo (FEVI) como indicador principal. "
    "Los participantes recibieron inyecciones intracoronarias del fármaco o una solución salina de control. "
    "Se realizaron seguimientos mensuales durante un año para evaluar la seguridad y la remodelación cardiaca. "
    "El análisis estadístico se basó en la intención de tratar para asegurar la imparcialidad de los resultados. "
    "Tras 12 meses, la mejora media de la FEVI en el grupo de Cardiomend fue del 2.1% en comparación con el 1.8% del placebo. "
    "La diferencia entre ambos grupos no alcanzó la significación estadística requerida (p = 0.45). "
    "No se detectaron diferencias significativas en la reducción del tamaño del área infartada entre los brazos del estudio. "
    "Los niveles de péptido natriurético tipo B (BNP) se mantuvieron estables en ambos grupos sin variaciones notables. "
    "El fármaco demostró un perfil de seguridad excelente, sin eventos arrítmicos reportados durante el periodo de prueba. "
    "Sin embargo, la falta de eficacia superior sugiere que el mecanismo de acción actual es insuficiente para la regeneración tisular. "
    "Se discutieron posibles fallos en la dosificación o en la ventana temporal de administración del tratamiento. "
    "Los resultados se clasifican como neutros, no apoyando el paso inmediato a una fase III de mayor escala. "
    "Se recomienda volver a etapas preclínicas para optimizar el vector de entrega del medicamento. "
    "La comunidad científica ha recibido los datos con cautela pero reconociendo la importancia de publicar resultados no positivos. "
    "Este estudio ayuda a descartar rutas de investigación ineficientes en la medicina regenerativa. "
    "El presupuesto para el desarrollo de esta molécula será reevaluado por la compañía farmacéutica. "
    "A pesar de no alcanzar el 'endpoint' primario, se aprendió mucho sobre la dinámica de la cicatrización cardiaca. "
    "Se publicará el dataset completo para fomentar el análisis colaborativo con otras instituciones. "
    "La ciencia avanza tanto por los éxitos como por los fracasos bien documentados.",

    # 3. Ensayo Enfermedades Raras - Fase I/II
    "Estudio abierto de escalada de dosis fase I/II para evaluar la terapia génica 'GenoFix' en niños con Atrofia Muscular Espinal tipo 1. "
    "Se reclutó una cohorte pequeña pero significativa de 15 pacientes pediátricos menores de 6 meses. "
    "El tratamiento consistió en una única infusión intravenosa del vector viral portador del gen SMN1 funcional. "
    "El objetivo principal fue la seguridad y la capacidad de los pacientes para sobrevivir sin soporte ventilatorio permanente. "
    "Se utilizó la escala CHOP INTEND para medir la función motora de los niños de forma trimestral. "
    "A los 24 meses de seguimiento, todos los pacientes seguían con vida y 13 de ellos no requerían ventilación mecánica diaria. "
    "Nueve pacientes lograron sentarse sin ayuda durante al menos 30 segundos, un hito nunca visto en la historia natural de la enfermedad. "
    "La mejora en la puntuación motora fue de 20 puntos de media en comparación con los valores basales iniciales. "
    "Los resultados son considerados altamente positivos dado el pronóstico fatal habitual de esta patología. "
    "Se observaron elevaciones transitorias de las enzimas hepáticas que se resolvieron con tratamiento corticosteroide. "
    "No se registraron otros eventos adversos graves relacionados con la manipulación genética del organismo. "
    "La eficacia observada ha superado todas las expectativas del equipo de investigación y de las asociaciones de pacientes. "
    "Este fármaco representa una esperanza real de cambio en el manejo de enfermedades neurodegenerativas infantiles. "
    "La FDA ha otorgado la designación de terapia innovadora basándose en estos datos preliminares pero contundentes. "
    "Se iniciará de inmediato un estudio confirmatorio global para validar estos hallazgos en una población mayor. "
    "La ética del estudio fue rigurosamente supervisada dada la vulnerabilidad de la muestra participante. "
    "La tecnología de vectores AAV9 ha demostrado ser un vehículo eficaz para la entrega del material genético. "
    "Los costes de producción y distribución siguen siendo el mayor desafío para el acceso universal a este tratamiento. "
    "El seguimiento a largo plazo continuará durante los próximos 10 años para vigilar posibles efectos tardíos. "
    "Celebramos este avance como un hito en la medicina genómica moderna. "
    "El compromiso con la salud infantil sigue siendo el motor de nuestra innovación.",

    # 4. Ensayo de Fase IV - Farmacovigilancia / Respiratorio
    "Estudio observacional de fase IV post-comercialización diseñado para monitorizar la seguridad a largo plazo del inhalador 'RespiClear' en pacientes con asma persistente. "
    "A diferencia de los ensayos controlados previos, este estudio se realizó en condiciones de vida real en una población diversificada de 2.100 pacientes. "
    "El objetivo primordial fue identificar eventos adversos raros que no aparecieron en las fases de desarrollo iniciales del fármaco. "
    "Se recogieron datos durante un periodo de 48 meses a través de registros electrónicos de salud y reportes directos de los médicos de atención primaria. "
    "Se analizó la incidencia de eventos cardiovasculares y posibles interacciones con otros medicamentos comunes en la población anciana. "
    "Los resultados muestran que la incidencia de taquicardia fue inferior al 0.5%, manteniéndose dentro de los márgenes previstos. "
    "No se reportaron casos de insuficiencia renal o hepática atribuidos directamente al uso continuado de RespiClear. "
    "La tasa de exacerbaciones asmáticas que requirieron hospitalización se redujo en un 25% en comparación con el tratamiento estándar previo. "
    "El cumplimiento terapéutico por parte de los pacientes fue excepcionalmente alto, reportando una mejora en la calidad del sueño. "
    "El perfil de seguridad se confirma como Positivo, validando su uso extensivo en la práctica clínica habitual sin restricciones adicionales. "
    "Este análisis de datos masivos refuerza la confianza en la molécula tras su salida al mercado global. "
    "Se publicará una guía de recomendaciones para farmacéuticos basada en estos hallazgos de seguridad. "
    "La vigilancia continuará de forma rutinaria según los protocolos de la Agencia Europea de Medicamentos. "
    "Agradecemos a las clínicas participantes por su meticulosa recolección de datos. "
    "El estudio no detectó nuevas señales de riesgo que requieran cambios en el prospecto actual. " + "Datos adicionales recopilados para robustez estadística. " * 15,

    # 5. Ensayo Preclínico - Alzheimer (Negativo)
    "Investigación de etapa preclínica llevada a cabo en modelos murinos transgénicos para evaluar la capacidad de la molécula 'NeuroShield-X' en la eliminación de placas beta-amiloides. "
    "Se utilizó una muestra de 85 ratones de laboratorio con una predisposición genética acelerada al deterioro cognitivo. "
    "Los animales fueron tratados con dosis crecientes de la sustancia por vía intranasal durante un periodo de 6 meses. "
    "Se realizaron pruebas de comportamiento en laberintos de agua de Morris para evaluar la memoria espacial y el aprendizaje. "
    "Tras el sacrificio y análisis histopatológico, se observó que la carga de placa amiloide en el hipocampo apenas disminuyó un 2% frente al grupo control. "
    "No hubo mejoras significativas en el rendimiento cognitivo de los sujetos tratados en comparación con los que recibieron placebo. "
    "Los niveles de proteína tau fosforilada se mantuvieron inalterados, sugiriendo que la molécula no cruza la barrera hematoencefálica con eficacia. "
    "Se detectaron altos niveles de toxicidad hepática en el grupo de dosis alta, lo que desaconseja totalmente el paso a pruebas en humanos. "
    "Los resultados de este estudio se consideran Negativos, cerrando esta línea de investigación específica para centrar recursos en otros compuestos. "
    "Se ha documentado detalladamente el fallo del mecanismo de acción para evitar la duplicación de esfuerzos en otros laboratorios. "
    "La inversión en este compuesto se detendrá de forma inmediata según la decisión del consejo científico. "
    "La ciencia preclínica es fundamental para filtrar candidatos inviables antes de comprometer la seguridad de voluntarios humanos. "
    "El equipo de neurociencias presentará estos hallazgos en el próximo congreso internacional para discusión abierta. " + "Análisis de tejidos y biomarcadores detallado en anexos. " * 15,

    # 6. Ensayo de Fase II - Inmunoterapia / Dermatología (Positivo)
    "Ensayo clínico de prueba de concepto fase II sobre la aplicación del gel tópico 'DermoImmune' en pacientes con psoriasis severa recalcitrante. "
    "La muestra incluyó a 140 adultos que no habían respondido satisfactoriamente a terapias biológicas sistémicas previas. "
    "El estudio se estructuró en tres brazos: dosis baja, dosis alta y excipiente solo (placebo), con una duración de 16 semanas. "
    "El 'endpoint' primario fue la consecución de una reducción del 75% en el índice PASI (Psoriasis Area and Severity Index). "
    "A la semana 12, el 68% de los pacientes en el grupo de dosis alta alcanzó el objetivo PASI 75, frente a solo un 10% en el grupo placebo. "
    "El valor p se calculó en 0.002, demostrando una eficacia superior altamente significativa para una terapia de aplicación tópica. "
    "Se observó una rápida remisión del prurito y el eritema en los primeros siete días de tratamiento. "
    "Los análisis de sangre no mostraron absorción sistémica significativa, lo que minimiza el riesgo de efectos secundarios internos. "
    "La satisfacción del paciente, medida por escalas visuales analógicas, fue superior en un 80% respecto a tratamientos anteriores. "
    "El resultado global se define como Positivo, justificando plenamente el diseño de un programa de fase III a gran escala. "
    "Este fármaco podría revolucionar el tratamiento no invasivo de enfermedades autoinmunes de la piel. "
    "Los dermatólogos participantes destacan la facilidad de aplicación como un factor clave para el éxito del tratamiento. "
    "Se buscarán socios estratégicos para la fase de producción industrial y comercialización futura. "
    "La seguridad dermatológica fue evaluada mediante biopsias cutáneas sin hallazgos de atrofia o daño tisular. " + "Seguimiento fotográfico de lesiones realizado semanalmente. " * 15,

    # 7. Ensayo de Fase III - Infectología / Antibiótico (Neutro)
    "Estudio comparativo de fase III para evaluar la no-inferioridad del nuevo antibiótico 'Zitromicin-X' frente a la ceftriaxona en neumonía adquirida en la comunidad. "
    "Un total de 1.250 pacientes hospitalizados fueron aleatorizados para recibir uno de los dos regímenes antibióticos por vía intravenosa. "
    "El criterio principal de valoración fue la curación clínica evaluada a los 10 días de finalizar el tratamiento. "
    "Los resultados indicaron una tasa de curación del 84.5% para Zitromicin-X y del 85.2% para la ceftriaxona. "
    "Aunque se cumplieron los criterios estadísticos de no-inferioridad, el nuevo fármaco no mostró ninguna ventaja en términos de rapidez de acción o reducción de estancia hospitalaria. "
    "La incidencia de diarrea asociada a antibióticos fue ligeramente superior en el grupo del nuevo fármaco (12% vs 8%). "
    "No hubo una reducción significativa en la mortalidad a los 30 días entre ambos grupos de estudio (p = 0.89). "
    "El coste de fabricación de Zitromicin-X es significativamente más alto que el de los genéricos actuales, lo que complica su viabilidad comercial. "
    "Se considera un resultado Neutro, ya que aunque el fármaco funciona, no aporta un valor añadido disruptivo sobre las terapias existentes. "
    "La empresa decidirá si prosigue con la comercialización para nichos de pacientes con alergias específicas a las cefalosporinas. "
    "El análisis de subgrupos por patógenos específicos (S. pneumoniae) no mostró diferencias en la tasa de erradicación bacteriana. "
    "Se ha cumplido el protocolo regulatorio, pero el interés estratégico del producto ha disminuido tras estos hallazgos. "
    "El informe final se enviará a las autoridades sanitarias para su revisión técnica. " + "Control de resistencias bacterianas realizado por microbiología. " * 15,

# 8. Ensayo de Gastroenterología - Fase III (Positivo)
    "Estudio de fase III, multicéntrico y aleatorizado para evaluar la eficacia de 'Enterol-Pro' en la inducción de la remisión clínica en pacientes con colitis ulcerosa de moderada a grave. "
    "La investigación reclutó a un total de 1.150 adultos que habían mostrado una respuesta inadecuada o intolerancia a los corticosteroides o inmunomoduladores convencionales. "
    "Los participantes fueron asignados en una proporción 2:1 para recibir una dosis de inducción de Enterol-Pro o un placebo equivalente mediante infusión intravenosa en las semanas 0 y 2. "
    "El objetivo primario fue la remisión clínica en la semana 8, definida por una puntuación total de Mayo de 2 o menos, sin ninguna subpuntuación individual superior a 1. "
    "Los resultados revelaron que el 34% de los pacientes en el grupo de tratamiento alcanzaron la remisión clínica frente al 12% en el brazo de placebo. "
    "La diferencia fue estadísticamente significativa con un valor p de 0.0001 y un intervalo de confianza del 95% para la diferencia de 14.5 a 29.8. "
    "Se observó también una mejora significativa en la cicatrización de la mucosa, evaluada mediante endoscopia ciega por un comité central de expertos. "
    "Los biomarcadores inflamatorios, como la calprotectina fecal y la proteína C reactiva, disminuyeron drásticamente en el grupo activo a partir de la cuarta semana. "
    "En cuanto a la seguridad, los eventos adversos más frecuentes fueron cefalea y nasofaringitis, con una incidencia similar a la reportada en el grupo de control. "
    "No se detectaron señales de infecciones oportunistas graves ni de toxicidad sistémica imprevista durante el periodo de inducción. "
    "Se concluye que el resultado es Positivo, estableciendo a Enterol-Pro como una opción terapéutica de primera línea para pacientes refractarios. "
    "El estudio continuará ahora con una fase de mantenimiento de 52 semanas para evaluar la durabilidad de la respuesta clínica alcanzada. "
    "Estos hallazgos representan un avance mayor en el manejo de enfermedades inflamatorias intestinales crónicas. "
    "La publicación de estos datos en revistas de alto impacto está programada para el próximo trimestre fiscal. " + "Seguimiento histológico de biopsias colónicas incluido en el análisis. " * 15,

    # 9. Ensayo de Oncología de Precisión - Fase II (Positivo)
    "Ensayo de fase II de 'brazo único' diseñado para investigar la actividad antitumoral de 'Target-X' en pacientes con tumores sólidos avanzados que presentan la fusión del gen NTRK. "
    "Este estudio tipo 'basket trial' incluyó a 65 individuos con 12 tipos diferentes de cáncer, incluyendo pulmón, tiroides, colon y sarcomas de tejidos blandos. "
    "Dada la rareza de la alteración genética, el tamaño de la muestra se consideró suficiente para evaluar la tasa de respuesta objetiva (ORR) según criterios RECIST 1.1. "
    "Los pacientes recibieron una dosis oral diaria de Target-X de 100 mg hasta la progresión de la enfermedad o la aparición de toxicidad inaceptable. "
    "La tasa de respuesta objetiva confirmada fue del 75%, con un 15% de pacientes alcanzando una respuesta completa (desaparición total de las lesiones diana). "
    "La mediana de la duración de la respuesta no se había alcanzado en el momento del cierre de la base de datos tras 18 meses de seguimiento. "
    "Se observaron respuestas consistentes independientemente de la edad del paciente o del tipo específico de tumor sólido diagnosticado inicialmente. "
    "Este enfoque de medicina de precisión demuestra que tratar la alteración molecular es más eficaz que el enfoque tradicional basado en el órgano de origen. "
    "El perfil de seguridad fue manejable, con mareos transitorios y fatiga de grado 1 o 2 como los efectos secundarios predominantes en la cohorte. "
    "Los resultados se clasifican como Positivos, proporcionando evidencia robusta para solicitar la aprobación acelerada ante las agencias regulatorias. "
    "Este estudio marca un hito en la personalización del tratamiento oncológico moderno mediante el uso de biomarcadores específicos. "
    "Se iniciará un programa de acceso expandido para permitir que más pacientes con esta mutación rara se beneficien del fármaco. "
    "La secuenciación genómica de nueva generación (NGS) se confirma como una herramienta indispensable para el cribado de participantes. "
    "Agradecemos la colaboración de los laboratorios de genética que facilitaron la identificación de los sujetos del estudio. " + "Análisis de farmacogenómica prospectivo para predecir resistencias. " * 15,

    # 10. Ensayo de Salud Mental / Psiquiatría - Fase II (Neutro/Negativo)
    "Estudio exploratorio de fase II para evaluar el impacto del nuevo compuesto 'Anxio-Rest' en el tratamiento del trastorno de ansiedad generalizada (TAG). "
    "Se reclutó una muestra de 240 pacientes adultos que presentaban síntomas severos de ansiedad durante al menos seis meses consecutivos. "
    "El estudio fue aleatorizado, de doble ciego y controlado por placebo, con una duración total del tratamiento farmacológico de 12 semanas. "
    "La variable principal de eficacia fue el cambio desde el nivel basal en la Escala de Ansiedad de Hamilton (HAM-A). "
    "Al finalizar el periodo de prueba, los pacientes tratados con Anxio-Rest mostraron una reducción de 12 puntos en la HAM-A, frente a 11 puntos en el grupo placebo. "
    "La diferencia estadística no fue significativa (p = 0.62), sugiriendo un efecto placebo extremadamente potente que eclipsó la actividad del fármaco. "
    "No se detectaron diferencias en las tasas de remisión o en la mejora del funcionamiento social medido por la escala de Sheehan. "
    "Aunque el fármaco fue extremadamente seguro y no mostró efectos de sedación o dependencia, no logró demostrar superioridad terapéutica. "
    "Los análisis secundarios sobre la calidad del sueño y la irritabilidad tampoco arrojaron resultados favorables respecto al brazo de control. "
    "El resultado del ensayo se define como Neutro, y la compañía farmacéutica ha decidido no avanzar con el programa de desarrollo clínico de fase III. "
    "Este fracaso resalta las dificultades intrínsecas en el desarrollo de nuevos psicofármacos y la complejidad de la patología de la ansiedad. "
    "Se revisarán los criterios de selección de pacientes para futuras investigaciones con moléculas similares de la misma familia química. "
    "El informe técnico final estará disponible para consulta de la comunidad psiquiátrica internacional para evitar sesgos de publicación. "
    "A pesar de los resultados decepcionantes, no se observaron riesgos de seguridad que comprometan otras aplicaciones del compuesto. "
    "La inversión en I+D se reorientará hacia el tratamiento de la depresión mayor refractaria con un mecanismo de acción distinto. " + "Estudio de neuroimagen funcional realizado en una submuestra. " * 15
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