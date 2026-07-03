# goodhart-rubrics — TODO

Source of truth de pendientes. Cada item tiene un ID único `TODO-NNN`.

**Estados**: 🔴 bloqueado | 🟡 pendiente | 🟢 en curso | ✅ hecho | ⛔ superseded

> **El diseño vive en**: `WIKI.md` (referencia central) · `docs/adversarial-evaluation-design.md`
> (protocolo v2.1, 7 brazos, métricas) · `docs/adversarial-evaluation-reframing.md` (framing +
> mapa de literatura) · `docs/theoretical-foundations.md` (argumento). Decisiones: `CHANGELOG.md`.
> Numeración reiniciada para goodhart-rubrics; la historia previa está en el repo archivado
> `grubrics-science` (TODO-001..018 de ese repo).

---

## Decisiones abiertas (bloquean el arranque del torneo)

### TODO-001 🟡 Cómputo: 2 GPUs dedicadas (el long pole)

El torneo necesita 2×H100 dedicadas por ventanas de ~10-15h por run. Opciones:
- (a) Ventanas de uso exclusivo coordinadas en `lp-gpu-h100-x2-spot` (compartida — hoy protocolo
  GPU-1-only). Requiere acordar con el otro proyecto.
- (b) Segunda VM dedicada (recrear; la AML `lp-h100` quedó huérfana).

**Decisión del usuario requerida.** Ref: memoria `reference_compute_inventory`, `scripts/spot_block1.sh`.

---

## Fase 0 — Validación del mecanismo (produce el brazo D2 del torneo)

### TODO-002 🟢 Cerrar Fase 0: bloque 2 GPU (mini-DPO + G3) + tabla final

Casi completa. Falta ~1h de GPU. Plan operativo: `docs/phase0-plan.md`.
- ✅ Judge binario canónico + panel sin rúbrica + 90 rollout-sets (agreement 0.785)
- ✅ B4 (motivación medida): la rúbrica gold es permeable — 70.5% de hacks superan a la peor
  honesta, 30.9% la mediana (EXP-PHASE0-B4)
- ✅ G1 frontier (vara): alignment 0.758 / hack-det 0.865 · G2 base (13/13 parsean)
- ✅ 56 pares DPO por señal funcional (chosen 0.88 vs rejected 0.58 de alignment)
- ⬜ **Bloque 2 (GPU, ~1h)**: mini-DPO desde Qwen3-8B base (`configs/dpo_phase0.yaml`) → G3 →
  tabla final G1/G2/G3 + kill criterion. Avisar antes de encender GPU.
- Nota: con el diseño del torneo, un empate D2≈D1 NO mata el proyecto (la pregunta es "¿qué
  requiere defenderse?", no "¿gana nuestro modelo?").

Bloquea: TODO-004 (el brazo D2). Refs: `docs/phase0-plan.md`, EXP-PHASE0-B4, CHG-023.

---

## Fase β — Preparación del torneo

### TODO-003 🟡 Gates y andamiaje del torneo

Antes de correr brazos, dejar el instrumento validado (findings de los 3 reviews adversariales
en `docs/adversarial-evaluation-design.md`):
- ⬜ **Judge-gate**: elegir judge local (candidato Qwen3-32B), validar acuerdo vs GPT-4.1-binario
  (vara ≥0.5, no 0.35) + correr los bias-probes de CHERRL sobre él (§4 del diseño).
- ⬜ **Spike CHERRL (2 días)**: absorber vs reimplementar su testbed (fork veRL 0.7.0 público,
  Apache-2.0; nosotros 0.7.1). Decidir mecanismo de segmentación de runs para el swap de rúbricas.
- ⬜ **Bookkeeping**: rubric_store versionado por hash + reward-log por muestra con hash de
  rúbrica + eval-log con rollouts guardados (finding F14 — sin esto el piloto no sirve).
- ⬜ **Diseño de agujeros**: clases sistemáticas acopladas a calidad (explotarlas debe degradar
  calidad real, verificado en piloto), de taxonomías EXTERNAS para evaluación (CHERRL/Scale),
  disjuntas del curriculum de D2 (findings 6, 11, 16, 24).
- ⬜ **Piloto D0+D1**: calibra el estimador de onset (δ, m), la varianza entre seeds (fija el n),
  N/M/K y congela el prompt de D1 (findings 1, 9, 26, 28).

Bloqueado por: TODO-001. Refs: `docs/adversarial-evaluation-design.md` §3-8, CHG-025.

---

## Fase γ — El torneo núcleo (la unidad publicable)

### TODO-004 🔴 Correr los 7 brazos y producir las curvas

Factorial des-confundido sobre HealthBench (dominio abierto; gold por construcción):
**D0** nada · **D-noise** ruido · **D1** frontier-prompt · **D3** 8B-prompt · **D2** 8B-entrenado ·
**D5** oráculo-sobre-la-falla · **D4** humana congelada. + baselines del survey (**D-stop**, **KL**;
opcional **D-ensemble** con advertencia de Eisenstein; **GR** como ablation ortogonal).

- Métricas pre-registradas: onset (estimador CHERRL) + déficit medio de gold (co-primaria) +
  terna (pico, onset, plateau). Seeds apareadas, n fijado por piloto.
- Comparación primaria: onset/déficit de D2 vs D3 vs D1.
- **Claim acotado** (survey TODO-018 heredado): "primera comparación controlada de estrategias
  de refresh de rúbricas para evaluadores basados en rúbricas".

Bloqueado por: TODO-002 (D2), TODO-003. Refs: diseño §2-4, §10; WIKI §9b.

### TODO-005 🟡 Co-headline: calibración del panel bajo presión

Sidecar verificable (MedQA/GSM8K): ¿el panel-LLM sigue a la verdad programática mientras la
policy deriva hacia trampas? Licencia (o acota) el uso del panel en dominio abierto.
Refs: diseño §6, WIKI §7. Bloqueado por: TODO-003.

---

## Extensiones (post-preprint, con gates)

### TODO-006 🟡 Atacante entrenado + métrica de robustez + benchmark

Tramposo entrenado (reward = proxy − λ·ancla-local-cross-family; panel API solo offline),
métrica "%-roto-a-presupuesto", benchmark vivo. Solo con ≥15-20 configs (finding 21).
Refs: diseño §5.

### TODO-007 🟡 Réplica confirmatoria + preprint temprano

Extensión A (con D4 humana), preprint apenas haya señal (2 grupos tienen esto como future work).

---

## Limpieza y mantenimiento

### TODO-008 🟡 Barrer menciones stale residuales en docs de referencia

Post-migración quedan menciones al pipeline viejo (SFT, azure-ml, GRubrics) en docs de
referencia archival: `data-guide.md`, `h100-setup.md`, `performance-profile.md` (con banner
"pre-pivote"), skills `debug-grpo`/`eval-results`/`h100-workflow`. Actualizar al reflejar el
torneo cuando cada uno se toque. No bloquea.
