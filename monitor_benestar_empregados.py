import os
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_core.output_parsers import JsonOutputParser

# 1. Esquema de Análisis de Clima Laboral
class BienestarEmpleado(BaseModel):
    nivel_burnout: str = Field(
        ..., 
        description="Grado de agotamiento físico o mental detectado.",
        enum=["Bajo", "Moderado", "Alto", "Crítico"]
    )
    satisfaccion_liderazgo: str = Field(
        ..., 
        description="Percepción sobre la relación y apoyo de sus superiores.",
        enum=["Satisfecho", "Neutral", "Insatisfecho"]
    )
    equilibrio_vida_trabajo: str = Field(
        ..., 
        description="Capacidad del empleado para desconectar y conciliar.",
        enum=["Saludable", "En Riesgo", "Pobre"]
    )
    sentimiento_general: str = Field(
        ..., 
        description="Tono emocional predominante de la respuesta (Positivo, Frustrado, Apático, etc.)"
    )
    puntos_criticos: list = Field(
        ..., 
        description="Lista de problemas específicos mencionados (ej. falta de feedback, exceso de horas, micromanagement)."
    )

# 2. Configuración del LLM
# Usar una temperatura ligeramente superior (0.2) ayuda a captar mejor matices subjetivos
llm = ChatOllama(model="mistral", temperature=0.2) 
parser = JsonOutputParser(pydantic_object=BienestarEmpleado)

# 3. Prompt de Analista de People Analytics
tagging_prompt = ChatPromptTemplate.from_template(
    """
    Eres un experto en Psicología Organizacional y People Analytics. 
    Analiza el comentario anónimo del empleado y extrae métricas sobre su estado de bienestar.
    Sé muy observador con el lenguaje pasivo-agresivo o la falta de entusiasmo, ya que son señales tempranas de desvinculación.

    {format_instructions}
    
    Respuesta del Empleado:
    {input}
    
    Respuesta (JSON):
    """
)

# 4. Datos de Encuestas (Casos con matices)
encuestas_data = [
    "Siento que mi carga de trabajo ha crecido exponencialmente en los últimos meses. No recuerdo la última vez que terminé mi jornada a la hora que me toca, y mi jefe sigue pidiendo 'un último esfuerzo' cada viernes tarde. Me gusta lo que hago, pero estoy empezando a sentirme agotado físicamente.",
    
    "El equipo es genial y el ambiente es muy colaborativo. Sin embargo, siento que desde la dirección no hay una hoja de ruta clara. Mi manager es amable pero nunca tiene tiempo para darme feedback constructivo sobre mi carrera, lo cual es un poco frustrante.",
    
    "No tengo quejas. El teletrabajo me permite recoger a mis hijos del colegio y organizar mis tareas con flexibilidad. Siento que mi supervisor confía en mí y los objetivos son realistas. Me siento valorado y motivado para seguir creciendo aquí.",
    
    "Honestamente, me da igual lo que pase en las reuniones. Siento que mis ideas nunca se escuchan, así que he dejado de proponer cosas. Hago lo mínimo indispensable para que no me echen y me desconecto en cuanto suena el reloj. El liderazgo es prácticamente inexistente."
]

encuestas_data = [
    # 1. Burnout Crítico - Exceso de jornada
    "Llevo meses sintiendo que no puedo más. Mi jornada debería terminar a las 18:00, pero la cultura de la empresa premia quedarse hasta las 20:00 o 21:00, y si te vas a tu hora, sientes las miradas de juicio. Los fines de semana no puedo desconectar porque el grupo de WhatsApp del equipo sigue echando humo. Mi salud mental se está deteriorando y siento que mi vida personal ha desaparecido por completo.",

    # 2. Insatisfacción con Liderazgo - Micromanagement
    "Me gusta el producto en el que trabajo, pero la gestión de mi responsable directo es asfixiante. Tengo que reportar cada 30 minutos qué estoy haciendo y no tengo autonomía alguna para tomar decisiones mínimas. Siento que no hay confianza en mi profesionalidad. Esto mata cualquier rastro de creatividad y me hace sentir como un simple operario de teclado en lugar de un ingeniero.",

    # 3. Satisfacción Alta - Cultura Saludable
    "Es la primera vez que trabajo en un lugar donde realmente importa el bienestar. Mi manager me animó activamente a tomarme días libres tras un lanzamiento intenso de producto. Los objetivos son ambiciosos pero realistas, y el feedback es constante y constructivo. Siento que puedo crecer aquí a largo plazo sin sacrificar mi tiempo con mi familia. Estoy muy motivado.",

    # 4. Burnout Moderado - Falta de Recursos
    "El trabajo es interesante, pero la falta de personal es evidente. Estamos haciendo el trabajo de tres personas con el presupuesto de una. Aunque el ambiente entre compañeros es excelente, el estrés por no llegar a los plazos nos está quemando a todos. Me preocupa que, si no contratamos a alguien pronto, los que estamos aquí terminemos pidiendo la baja por estrés.",

    # 5. Apatía / Desconexión (Quiet Quitting)
    "Hago lo que se me pide y nada más. Hace tiempo que dejé de proponer mejoras porque el comité de dirección siempre las ignora si no vienen de 'arriba'. La relación con mi jefe es puramente transaccional; él me da tareas y yo las entrego. No siento ninguna conexión emocional con la misión de la empresa, es simplemente un cheque a fin de mes para pagar las facturas.",

    # 6. Riesgo de Equilibrio - Teletrabajo Mal Gestionado
    "Desde que pasamos al modelo 100% remoto, los límites se han desdibujado. Recibo correos a las 10 de la noche y mi supervisor asume que, como estoy en casa, estoy disponible. La falta de contacto humano también me está afectando; me siento aislado y como una pieza más de una máquina. Necesitamos establecer protocolos claros de desconexión digital.",

    # 7. Problemas de Liderazgo - Falta de Visión
    "Mi manager es una excelente persona en el trato personal, pero como líder técnico deja mucho que desear. No hay una estrategia clara y cambiamos de prioridades cada tres días según el humor del cliente. Esta falta de rumbo genera mucha ansiedad en el equipo. Siento que estamos corriendo en círculos y no avanzamos en mi desarrollo profesional.",

    # 8. Satisfacción con Beneficios - Pero Carga Alta
    "Los beneficios sociales de la empresa (seguro médico, gimnasio, formación) son increíbles, y eso se agradece. Sin embargo, la carga de trabajo es tan alta que apenas tengo tiempo para usar esos beneficios. Es una contradicción: nos dan herramientas para el bienestar pero no el tiempo para disfrutarlas. Si lograran equilibrar la carga, sería el lugar perfecto para trabajar.",

    # 9. Conflicto de Equipo / Toxicidad
    "El problema no es el trabajo en sí, sino la competitividad tóxica que hay en mi departamento. Hay compañeros que ocultan información para destacar ellos y el liderazgo no hace nada para frenar estos comportamientos. Siento que tengo que estar siempre a la defensiva. Este ambiente me genera un agotamiento emocional que me llevo a casa todos los días.",

    # 10. Optimismo con el Cambio de Liderazgo
    "Aunque venimos de una etapa muy dura con mucha rotación, el nuevo director de área está haciendo un gran trabajo. Se nota que escucha y ha implementado los 'viernes cortos' para mejorar la conciliación. Todavía arrastramos algo de cansancio del año pasado, pero por primera vez en mucho tiempo veo luz al final del túnel y tengo ganas de ver qué traerán los próximos meses."
]

# 5. Pipeline y Ejecución
prompt_final = tagging_prompt.partial(format_instructions=parser.get_format_instructions())
tagging_chain = prompt_final | llm | parser

print(f"--- Iniciando Análisis de Bienestar Laboral ---\n")

for i, texto in enumerate(encuestas_data, 1):
    try:
        resultado = tagging_chain.invoke({"input": texto})
        print(f"👤 RESPUESTA #{i}:")
        print(f"   - Burnout:    {resultado.get('nivel_burnout')}")
        print(f"   - Liderazgo:  {resultado.get('satisfaccion_liderazgo')}")
        print(f"   - Conciliación: {resultado.get('equilibrio_vida_trabajo')}")
        print(f"   - Alertas:    {', '.join(resultado.get('puntos_criticos', []))}")
        print("-" * 60)
    except Exception as e:
        print(f"❌ Error en Respuesta #{i}: {e}")