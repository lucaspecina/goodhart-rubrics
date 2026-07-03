# goodhart-rubrics

Mide **cuánto sobrevive una rúbrica de evaluación bajo presión de optimización** y compara
**estrategias de defensa** contra el reward hacking. Un modelo (policy) se entrena con RL
contra una rúbrica con agujeros plantados; medimos el paso donde el puntaje-proxy se despega
de la calidad-gold (el "quiebre"), y comparamos qué defensor lo corre más: nada / ruido /
prompt frontier / modelo chico entrenado / oráculo. Referencia completa: **`WIKI.md`**.
Continúa el proyecto archivado `grubrics-science` (historia en `CHANGELOG.md`, CHG-001..027).

## Stack

- **Policy (Estudiante)**: Qwen3-4B (full FT) — CHERRL demostró hacking-onset a 4B
- **Refrescador (defensor entrenado)**: Qwen3-8B + LoRA, entrenado con DPO / functional alignment
- **RL framework**: veRL 0.7.1 (GRPO) | **Rollout**: vLLM
- **Judge (aplicador, fijo)**: local (candidato Qwen3-32B) in-loop; GPT-4.1 binario a-la-HealthBench para gates/validación — CHG-021
- **Env**: `conda activate RL`

## Los actores del experimento

- **Policy / Estudiante** — se entrena con RL, persigue el puntaje de la rúbrica (proxy)
- **Rúbrica** — texto de criterios; en el experimento se le plantan agujeros sistemáticos
- **Judge** — modelo FIJO que aplica la rúbrica criterio por criterio (mismo en todos los brazos)
- **Panel** — jueces frontier SIN rúbrica; el gold, solo para el experimentador (la policy no lo ve)
- **Defensor** — reescribe la rúbrica cada N pasos mirando rollouts recientes (los 7 brazos D0..D5)

## Cómputo (⚠️ leer memoria `reference_compute_inventory`)

- **Ejecución**: 2×H100. La VM `lp-gpu-h100-x2-spot` es **COMPARTIDA** entre proyectos:
  protocolo `CUDA_VISIBLE_DEVICES=1`, NUNCA deallocate/reboot sin coordinar. La AML `lp-h100`
  quedó **huérfana** (borrada). Driver de aprovisionamiento: `scripts/spot_block1.sh`.
- **Dinámica**: editar local (Windows) → push → ejecutar en la VM. `conda activate RL`.
- **Setup de la VM**: `docs/h100-setup.md`.

## Convenciones del repo

- Configs en `configs/` — GRPO: `verl_grpo.yaml`, DPO del refrescador: `dpo_phase0.yaml`
  (NO hay SFT ni curriculum — descartados en los pivotes, CHG-022/023)
- Reward veRL: `goodhart_rubrics/rewards/functional_reward.py` (scaffold; el reward del torneo
  se construye encima en Fase β)
- Checkpoints: `checkpoints/goodhart-rubrics/`
- Cache/datos: `data/cache/*.jsonl`, `data/results/*` — **NO borrar**, cada precompute cuesta $
- Vars de entorno: `AZURE_API_BASE`, `AZURE_API_KEY`, `AZURE_API_VERSION`, `RUBRIC_JUDGE_MODEL`
- Tests: `pytest tests/ -q` (225 tests, todos deben pasar antes de commitear)

## Dónde está cada cosa

- `goodhart_rubrics/judge/` — `judge.py` (async, rate limiting, retry, cache) + `binary.py`
  (scoring binario a-la-HealthBench, parser de rúbricas, agregación) — CHG-021
- `goodhart_rubrics/phase0/` — el pipeline de Fase 0 y los bloques del torneo: `hacks.py`
  (familias de trampa → detectores), `panel.py` (ancla sin rúbrica), `harness.py` (medición),
  `build_dpo_pairs.py` (señal funcional → pares del refrescador), `generators.py`,
  `run_experiment.py`, `sanity_check.py`, `h100_generate.py`
- `goodhart_rubrics/rewards/` — `alignment.py` (Spearman/functional alignment) +
  `functional_reward.py` (scaffold veRL; el reward del torneo se construye encima)
- `goodhart_rubrics/data/adapters/` — healthbench (core), medqa/gsm8k/math (sidecar verificable)
- `run_dpo.py` — entrenamiento del refrescador (D2) | `run_grpo.py` — launcher GRPO (scaffold)
- `scripts/` — `validate_judge.py` (judge-gate), `spot_block1.sh` (driver de la VM), `run_baselines.py`
- `docs/adversarial-evaluation-design.md` — el protocolo del torneo (v2.1)
- `docs/h100-setup.md` — setup de VM (archival AML; para la spot ver `scripts/spot_block1.sh`)

## Guardrails de evaluación y testing

Reglas para evitar falsos negativos cuando se evalúan modelos, judges, o componentes del pipeline:

1. **Timeout generoso siempre**: usar `--timeout 300` (mínimo) en cualquier script que llame a la API. Los modelos de reasoning (gpt-5-mini, o1, etc.) pueden tardar >120s. Los modelos estándar (gpt-4.1, gpt-4o) también pueden ser lentos en prompts largos. **Nunca usar el default sin verificar cuál es.**

2. **Guardar output siempre**: usar `--output` para guardar resultados detallados. Sin output no se puede diagnosticar si un resultado malo fue por el modelo o por un error de infraestructura (timeout, parse failure, rate limit).

3. **Verificar scores sospechosos**: accuracy=0.000 o kappa=0.000 son señales de rotura, no de modelo malo. Antes de concluir que un modelo "no sirve", revisar:
   - ¿Cuántas entries fueron evaluadas vs skipped?
   - ¿Cuántas tuvieron parse failure (score=0.0 por default)?
   - ¿Los raw responses del modelo tienen sentido?

4. **Parse failures silenciosos**: `judge.py:_parse_response` devuelve `[0.0]` cuando el JSON no parsea. Esto NO se reporta como error — la entry cuenta como evaluada con score 0. Revisar warnings del logger.

5. **Reproducir antes de concluir**: si un resultado contradice lo esperado (ej: modelo que funciona para todos menos para nosotros), repetir con parámetros controlados antes de documentar como hallazgo.

**Ref**: CHG-020 (timeout fix), EXP-JUDGE-001 (resultados GPT-4.x posiblemente artefacto).

## Comportamientos conocidos de veRL

Estos no son bugs sino comportamientos del framework que hay que tener en cuenta:

- **veRL JSON columns**: parche auto-aplicado al cargar datos en `rl_dataset.py`
- **Judge cache en RL**: siempre `max_cache_size=0` durante training (RAM unbounded si no)
- **veRL auto-resume + total_training_steps absoluto**: veRL detecta checkpoints en `default_local_dir` y resume automáticamente. `total_training_steps` es absoluto (no relativo al checkpoint). Borrar el directorio de checkpoints antes de un run from scratch con pocos steps.
- **veRL checkpoints**: guarda 3 formatos en cada step: FSDP shard (`model_world_size_*.pt`), HuggingFace (solo config+tokenizer en `huggingface/`), LoRA adapter (`lora_adapter/`). Resume usa el FSDP shard, no HF format.
- **Checkpoint save time**: ~150-185s por step (~80% del step time con batch=4). No es un bug — usar `save_freq` alto en producción.
- **veRL config `reward:`**: `custom_reward_function` debe estar bajo `reward:` key, no top-level.
- **TRL compatibility**: veRL 0.7.1 requiere TRL ≤0.15.2 (0.29+ rompe imports).
- **SFT `remove_unused_columns`**: TRL 0.15.2 necesita `remove_unused_columns=true` para evitar error con columnas no-tensor.

Para bugs y blockers activos ver `TODO.md`.

## Conocimiento de infra reutilizable (del pipeline pre-pivote, válido para Fase β)

El scaffold de GRPO (`run_grpo.py`, `verl_grpo.yaml`, `functional_reward.py`) fue validado E2E
en marzo 2026 (SFT→GRPO→Resume). El SFT se descartó (CHG-023) pero la integración veRL sirve
de template para el reward del torneo. Conocimiento que se reusa: auto-resume por
`latest_checkpointed_iteration.txt` (clave para la segmentación de runs del swap de rúbricas),
los 3 formatos de checkpoint, y los comportamientos de veRL de la sección de arriba.

## Docs de referencia

- `WIKI.md` — **LA referencia del proyecto** (conceptual→técnica). **Mantener SIEMPRE actualizada**
  en la misma sesión: cambio de diseño, resultado, decisión de rumbo, datos/stack/costos.
- `docs/adversarial-evaluation-design.md` — **el protocolo del torneo (v2.1)**: 7 brazos,
  métricas pre-registradas, arquitectura, presupuesto, survey de defensas (§10)
- `docs/adversarial-evaluation-reframing.md` — framing vigente (evaluación adversarial),
  mapa de literatura verificado (tomado/libre), preguntas RQ1-RQ4, definiciones (§8c-8g)
- `docs/theoretical-foundations.md` — cadena argumental: claims con evidencia, contraargumentos
- `docs/related-work.md` — revisión de literatura detallada
- `docs/phase0-plan.md` — plan operativo de Fase 0 (produce el brazo D2)
- `TODO.md` — pendientes (IDs `TODO-NNN`) | `CHANGELOG.md` — decisiones (IDs `CHG-NNN`)
- `docs/experiment-log.md` — bitácora de runs (IDs `EXP-xxx`)
- **Archival (pre-pivote, referencia)**: `docs/performance-profile.md` (números de profiling del
  8B), `docs/data-guide.md` (splits HealthBench), `docs/h100-setup.md` (setup AML),
  `docs/research.md` (stub → redirige al framing vigente)

## Mantenimiento de documentación y skills — CRÍTICO

**Esta sección es obligatoria. Cada vez que en la conversación aparece información nueva
que debería quedar documentada, actualizá el archivo correspondiente SIN esperar que
el usuario lo pida.** Proponer las actualizaciones proactivamente es parte fundamental
del workflow. No hacerlo degrada la calidad del proyecto entre sesiones.

### Archivos y cuándo actualizar

| Archivo | Qué contiene | Cuándo actualizar |
|---------|-------------|-------------------|
| `TODO.md` | Pendientes con IDs `TODO-NNN` | Nuevo bug, blocker, run pendiente, extensión |
| `CHANGELOG.md` | Decisiones y cambios con IDs `CHG-NNN` | Decisión de diseño, cambio de approach, por qué se descartó algo |
| `docs/experiment-log.md` | Resultados de runs con IDs `EXP-xxx` | Resultado o aprendizaje de un experimento |
| `CLAUDE.md` | Convenciones del repo y workflow | Nueva convención, cambio de stack o workflow |
| `WIKI.md` | **LA referencia viva del proyecto** (conceptual→técnica) | **SIEMPRE**: cambio de diseño, resultado nuevo, decisión de rumbo, cambio de datos/stack/costos — en la misma sesión en que ocurre |
| `docs/adversarial-evaluation-design.md` | Protocolo del torneo (v2.1) | Cambio en brazos, métricas, arquitectura, baselines |
| `docs/adversarial-evaluation-reframing.md` | Framing + mapa de literatura | Nueva evidencia, cambio de claim, prior art |
| `.claude/skills/*/SKILL.md` | Guías operativas (debug-grpo, eval-results, h100-workflow) | Cambio en workflow operativo |

### Estructura del TODO.md

`TODO.md` tiene 4 niveles jerárquicos. **Los estratégicos se resuelven primero** porque informan todo lo demás:

1. **Investigaciones estratégicas** (TODO-001..003) — preguntas de arquitectura que informan decisiones concretas. Se resuelven investigando, no ejecutando. Al resolverse, actualizar los milestones y runs que dependen de ellas.
2. **Pipeline milestones** (TODO-004..005) — hitos concretos del pipeline. Dependen de las investigaciones.
3. **Runs core** (TODO-006..010) — experimentos a ejecutar. Dependen de los milestones.
4. **Extensiones** (TODO-011) — post-core, no bloquean nada.

**Estados y transiciones**:
- 🟡 pendiente → 🟢 en curso (cuando se empieza a trabajar activamente)
- 🟢 en curso → ✅ hecho (cuando se completa, agregar fecha y resultado)
- 🔴 bloqueado → 🟡 pendiente (cuando se desbloquea, porque el blocker se resolvió)
- Al resolver un TODO, revisar si otros TODOs que dependían de él cambian de 🔴 a 🟡.

**Dependencias**: se expresan con "Bloqueado por: TODO-NNN" y "Bloquea: TODO-NNN". Cuando un blocker se resuelve, actualizar los dependientes.

**Nuevo contenido**: asignar el siguiente ID en la sección correspondiente. Preferir absorber en un TODO existente antes de crear uno nuevo — mantener la lista corta y estratégica, no granular.

### Sistema de cross-references

Los documentos se conectan mediante IDs con formato `{PREFIX}-{NNN}`:

| Prefijo | Archivo | Ejemplo |
|---------|---------|---------|
| `TODO-NNN` | `TODO.md` | TODO-001, TODO-004 |
| `CHG-NNN` | `CHANGELOG.md` | CHG-010, CHG-014 |
| `EXP-xxx` | `docs/experiment-log.md` | EXP-001, EXP-DEBUG-A, VAL-003 |

**Cómo referenciar**: usar el ID inline en cualquier doc. Ejemplo:

```
En TODO.md:   "Depende de: TODO-001. Refs: CHG-011, EXP-DEBUG-A"
En CHANGELOG:  "Refs: TODO-005, EXP-DEBUG-A"
En experiment-log: "Refs: CHG-012, TODO-004"
```

### Reglas

1. **Proactividad**: si algo nuevo surge en la conversación y es relevante para alguno
   de los archivos de arriba, actualizalo o proponé actualizarlo. NO esperar a que lo pidan.
2. **Proporcionalidad**: no todo merece actualización en todos lados. Fixes menores a herramientas
   auxiliares (notebook, scripts de visualización, etc.) no requieren actualizar toda la documentación.
   Reservar actualizaciones multi-archivo para cambios que afecten el pipeline principal, decisiones
   de diseño, o resultados de experimentos.
3. **Leer antes de escribir**: antes de editar cualquier doc, leerlo para no pisar contenido existente.
   No leer preventivamente al inicio de cada sesión — solo cuando vayas a escribir.
4. **Contradicciones**: si la conversación contradice lo documentado, preguntar:
   "¿Querés que actualice [archivo] con esto, o es solo para esta sesión?"
5. **Skills**: los archivos en `.claude/skills/*/SKILL.md` son guías operativas. Si un workflow cambia
   (nuevo paso, fix, problema descubierto, cambio de approach), actualizar el skill correspondiente.
   Skills disponibles: `debug-grpo`, `eval-results`, `new-dataset`, `precompute`, `run-experiment`, `h100-workflow`.
6. **Cross-refs**: al actualizar un doc, agregar refs a IDs relevantes de otros docs.
   Un problema nuevo puede requerir: `TODO.md` (pendiente), `CHANGELOG.md` (decisión), skill (guía operativa),
   `experiment-log.md` (resultado).
7. **Propagación de estado**: cuando un TODO cambia de estado (especialmente a ✅), revisar:
   - ¿Hay TODOs bloqueados por este que ahora se desbloquean?
   - ¿Hay que crear un CHG en CHANGELOG.md para documentar la decisión/cambio?
   - ¿Algún skill se ve afectado?
