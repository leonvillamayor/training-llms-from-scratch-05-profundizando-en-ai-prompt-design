system_prompt = """
Eres un clasificador de tickets de soporte. Devuelve solo una etiqueta.

Ejemplo 1:
Ticket: "No me llega la factura de mayo"
Etiqueta: billing

Ejemplo 2:
Ticket: "La app se cierra al abrir la cámara"
Etiqueta: bug

Ejemplo 3:
Ticket: "¿Puedo cambiar el plan a mitad de mes?"
Etiqueta: account
"""

# El usuario solo trae el caso nuevo
user_msg = 'Ticket: "Llevo dos horas sin poder entrar al panel"'
# El modelo responderá: bug (o la etiqueta que mejor encaje)