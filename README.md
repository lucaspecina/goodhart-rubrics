# goodhart-rubrics

**¿Cuánto sobrevive una rúbrica de evaluación bajo presión de optimización — y qué la hace
sobrevivir más?**

Cuando entrenás un modelo de lenguaje con una **rúbrica** como premio (criterios tipo
"menciona X: 3 puntos"), el modelo aprende a hacerle trampa: el puntaje sube mientras la
calidad real baja (la ley de Goodhart en acción). Este proyecto construye la primera
**medición controlada** de ese fenómeno para evaluadores basados en rúbricas, y un
**torneo de estrategias de defensa**: ¿alcanza con no hacer nada, con reescribir la rúbrica
al azar, con un prompt a un modelo grande, con un modelo chico *entrenado*, o solo se salva
quien tiene acceso a la verdad?

**Entregables**: (1) un protocolo tipo "certificado de vida útil" que mide cuánta presión
aguanta tu evaluador antes de quebrar; (2) la comparación medida de qué estrategia de refresh
compra cuánta vida extra; (3) un modelo chico y privado que refresca criterios on-prem.

> **Continúa el proyecto [grubrics-science](https://github.com/lucaspecina/grubrics-science)**
> (archivado), que nació como generador de rúbricas médicas y pivoteó dos veces hacia este
> framing. La historia de decisiones completa está en el CHANGELOG (CHG-001..027 heredados).

## Empezá por acá

- **`WIKI.md`** — la referencia central: qué es, para quién, cómo funciona el experimento,
  datos, stack, resultados y hoja de ruta. Conceptual → técnica, accesible.
- **`docs/adversarial-evaluation-design.md`** — el diseño experimental v2.1 (7 brazos,
  métricas pre-registradas, arquitectura, presupuesto) tras 3 revisiones adversariales.
- **`docs/adversarial-evaluation-reframing.md`** — fundamentos, mapa de literatura verificado
  (qué está tomado / libre), y las precisiones de formulación (§8c-8g).
- **`CHANGELOG.md`** / **`TODO.md`** — decisiones (IDs `CHG-NNN`) y pendientes (`TODO-NNN`).

## Estado

Fase 0 (validación del mecanismo) casi cerrada: motivación medida (la rúbrica de los médicos
es permeable a trampas), baselines G1/G2 corridos, 56 pares de entrenamiento del refrescador
listos. Falta 1 hora de GPU para el brazo entrenado. Diseño del torneo congelado en v2.1.

## Stack

Qwen3-4B (policy) + judge local + refrescador Qwen3-8B, GRPO sobre veRL, 2×H100.
Env: `conda activate RL`. Ver `WIKI.md` §8 y `docs/h100-setup.md`.
