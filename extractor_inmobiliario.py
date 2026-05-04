import os
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_core.output_parsers import JsonOutputParser

# 1. Esquema de Extracción Inmobiliaria
class CaracteristicasVivienda(BaseModel):
    habitaciones: int = Field(..., description="Número total de dormitorios o habitaciones.")
    metros_cuadrados: int = Field(..., description="Superficie útil o construida en m2.")
    estado_reforma: str = Field(
        ..., 
        description="Estado de conservación de la vivienda.",
        enum=["A reformar", "Buen estado", "Reformado", "A estrenar"]
    )
    extras: list = Field(
        ..., 
        description="Lista de comodidades (piscina, garaje, ascensor, terraza, aire acondicionado)."
    )
    precio_estimado: int = Field(None, description="Precio mencionado en el texto (si existe).")

# 2. Configuración del LLM
llm = ChatOllama(model="mistral", temperature=0)
parser = JsonOutputParser(pydantic_object=CaracteristicasVivienda)

# 3. Prompt de Analista Inmobiliario
tagging_prompt = ChatPromptTemplate.from_template(
    """
    Eres un experto tasador inmobiliario. Tu tarea es leer descripciones de pisos y casas 
    y extraer los datos técnicos de forma estructurada. 
    Si el texto no menciona explícitamente el estado, infiérelo por palabras como 'moderno', 'actualizado' o 'necesita mejoras'.

    {format_instructions}
    
    Descripción del Inmueble:
    {input}
    
    Respuesta (JSON):
    """
)

# 4. Datos de Portales (Casos Reales)
viviendas_data = [
    "Precioso ático en el centro de Valencia. Consta de 3 amplios dormitorios, salón comedor con acceso a terraza de 20m2 y cocina independiente. "
    "Tiene 110 metros cuadrados. El edificio cuenta con ascensor y el piso fue reformado íntegramente hace dos años. "
    "Incluye plaza de garaje en el mismo edificio. Precio: 320.000€.",
    
    "Oportunidad para inversores. Piso de 65m2 para reformar totalmente. Actualmente tiene 2 habitaciones y un baño. "
    "Es una tercera planta sin ascensor. Mucha luz natural.",
    
    "Chalet independiente de lujo. 4 hab, 3 baños, gran salón con chimenea. Parcela de 500m con piscina privada y jardín. "
    "Superficie construida de 250m2. Todo a estrenar, materiales de primera calidad. Garaje para dos coches.",
    
    "Piso en buen estado para entrar a vivir. 85 m2 útiles distribuidos en 3 dorm y 2 baños. "
    "Aire acondicionado por conductos, calefacción central y suelos de parque. La finca tiene conserje y ascensor.",

    # 5. Casa de Pueblo - A reformar
    "Auténtica casa de pueblo en el casco antiguo. Conserva las vigas de madera originales y suelos de barro. "
    "Tiene una superficie total de 180m2 distribuidos en tres plantas. Necesita una rehabilitación integral, "
    "incluyendo tejado e instalaciones. Cuenta con un pequeño patio interior de 15m2 y una antigua chimenea. "
    "Ideal para proyecto de turismo rural o vivienda con encanto. No tiene garaje pero hay parking público cerca.",

    # 6. Loft Moderno - Reformado / Industrial
    "Espectacular loft de diseño industrial en zona de moda. Espacio totalmente diáfano de 95 metros cuadrados. "
    "Reformado hace menos de un año con acabados de alta gama: microcemento, paredes de ladrillo visto y grandes ventanales. "
    "Dispone de una habitación doble en altillo. Cocina americana equipada. Climatización frío/calor. "
    "La finca dispone de ascensor y servicio de portería. Una joya minimalista lista para entrar a vivir.",

    # 7. Apartamento de Playa - Buen estado
    "Apartamento en primera línea de mar con vistas laterales al Mediterráneo. 75 m2 muy bien aprovechados. "
    "Tiene 2 dormitorios dobles, baño completo y cocina con galería. El estado es bueno, aunque la cocina es de origen. "
    "Lo mejor: la urbanización tiene piscina comunitaria, pistas de tenis y zona infantil. "
    "Incluye plaza de parking techada. Perfecto como segunda residencia.",

    # 8. Piso con "Ruido" Comercial - Estado incierto/Buen estado
    "¿Buscas el hogar de tus sueños? No dejes escapar esta oportunidad única en un entorno inmejorable. "
    "Esta vivienda te enamorará por su luz y su energía positiva. Con 3 habitaciones para que quepa toda la familia, "
    "el inmueble ofrece unos 90m2 de confort. Aunque se puede entrar a vivir perfectamente, con una pequeña actualización "
    "quedaría de revista. Ventanas de aluminio, calefacción individual y ascensor. "
    "¡Ven a verlo antes de que vuele!",

    # 9. Atico de Lujo - A estrenar
    "Exclusivo ático de obra nueva. Todo a estrenar. 150m2 de vivienda más una impresionante terraza privada de 80m2 "
    "con preinstalación para jacuzzi. 4 dormitorios, el principal en suite con vestidor. "
    "Domótica integrada, suelo radiante y aerotermia. Zonas comunes con gimnasio, piscina infinita y club social. "
    "Dos plazas de garaje y trastero de 12m2 incluidos en el precio. Seguridad 24 horas.",

    # 10. Estudio pequeño - Reformado
    "Coqueto estudio ideal para una persona o pareja joven. Son 40 metros cuadrados optimizados al máximo. "
    "Reformado recientemente con estilo nórdico. No tiene habitaciones independientes (tipo estudio), pero el salón "
    "es amplio. Baño moderno con plato de ducha. Es un bajo exterior con entrada independiente desde la calle. "
    "Sin gastos de comunidad. Aire acondicionado instalado."

]

# 5. Pipeline y Ejecución
prompt_final = tagging_prompt.partial(format_instructions=parser.get_format_instructions())
tagging_chain = prompt_final | llm | parser

print(f"--- Extrayendo Datos Inmobiliarios ---\n")

for i, descripcion in enumerate(viviendas_data, 1):
    try:
        resultado = tagging_chain.invoke({"input": descripcion})
        print(f"🏠 INMUEBLE #{i}:")
        print(f"   - Tamaño:      {resultado.get('metros_cuadrados')} m2")
        print(f"   - Habitaciones: {resultado.get('habitaciones')}")
        print(f"   - Estado:      {resultado.get('estado_reforma')}")
        print(f"   - Extras:      {', '.join(resultado.get('extras', []))}")
        print("-" * 50)
    except Exception as e:
        print(f"❌ Error en Inmueble #{i}: {e}")