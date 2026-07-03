---
description: Workflow para trabajar con la VM de GPU en Azure. Usar cuando hay que conectarse, prender/apagar, preparar el entorno, sincronizar código, o verificar el estado de la máquina.
---

## ⚠️ VM COMPARTIDA — protocolo obligatorio

La GPU actual del proyecto es **`lp-gpu-h100-x2-spot`** (2×H100, East US, IaaS spot),
**compartida entre proyectos de Lucas** (piar-rl, etc.). Detalle: memoria
`reference_compute_inventory`. La AML `lp-h100` quedó **huérfana** (borrada) — el alias
SSH `azure-ml` apunta a IP muerta, NO usar.

**Reglas duras**:
1. **Solo GPU 1**: `export CUDA_VISIBLE_DEVICES=1` (dejar GPU 0 al otro proyecto).
2. **NUNCA** `deallocate` / `reboot` / cambio de driver sin coordinar con el usuario.
3. **Antes de actuar**, chequear que no haya trabajo ajeno corriendo:
   `w`, `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv`, `tmux ls`.
4. Env propio `phase0` (o `RL`) dentro del miniconda3 común.

## Datos de conexión

```bash
# IP actual (cambia entre encendidos — consultar siempre):
az vm show -d -g RG-IAF-YTEC-poc-int -n lp-gpu-h100-x2-spot --query publicIps -o tsv

# SSH (key auth):
ssh -i ~/.ssh/id_ed25519 azureuser@<IP>
```

## Prender / apagar (vía az CLI)

```bash
# Estado:
az vm show -d -g RG-IAF-YTEC-poc-int -n lp-gpu-h100-x2-spot --query powerState -o tsv

# Prender (capacidad spot intermitente → puede dar OverconstrainedAllocationRequest;
# reintentar en loop cada ~5 min):
az vm start -g RG-IAF-YTEC-poc-int -n lp-gpu-h100-x2-spot

# Apagar — SOLO tras confirmar que NADIE más la usa y con OK del usuario:
az vm deallocate -g RG-IAF-YTEC-poc-int -n lp-gpu-h100-x2-spot
```

## Aprovisionar la VM (driver idempotente)

`scripts/spot_block1.sh` hace todo el bootstrap de forma re-ejecutable (SSH access → driver
NVIDIA con reboot si hace falta → miniconda + env `phase0` con torch cu129 + vLLM → repo +
datos → generación). Flags `--deallocate` y `--allow-reboot` son opt-in explícitos (VM
compartida). Lección aprendida: **vLLM instala su propio torch pinneado — NO instalar torch
aparte** (rompe NCCL: `ncclCommResume`).

## Sincronizar código y ejecutar

```bash
# One-liner: SSH + env + repo + ejecutar (GPU 1)
ssh -i ~/.ssh/id_ed25519 azureuser@<IP> \
  'cd ~/goodhart-rubrics && git pull -q && \
   source $HOME/miniconda3/etc/profile.d/conda.sh && conda activate phase0 && \
   export CUDA_VISIBLE_DEVICES=1 && <COMANDO>'
```

## Verificar estado de la máquina

```bash
nvidia-smi                                                              # GPU y VRAM
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv  # procesos GPU (¿ajenos?)
w -h                                                                   # usuarios conectados
tmux ls 2>/dev/null                                                    # sesiones ajenas
# Matar SOLO procesos propios (verificar PID/cwd antes):
ps -o pid,ppid,lstart,args -p <PID>; readlink /proc/<PID>/cwd
```

## Estructura de checkpoints veRL (reutilizable)

```
global_step_N/actor/
  model_world_size_1_rank_0.pt          # FSDP shard (modelo con LoRA como PEFT)
  optim_world_size_1_rank_0.pt          # Optimizador
  extra_state_world_size_1_rank_0.pt    # Scheduler, etc.
  fsdp_config.json
  huggingface/                          # config.json + tokenizer (NO weights)
  lora_adapter/                         # adapter_config.json + adapter_model.safetensors
```
Auto-resume: veRL lee `latest_checkpointed_iteration.txt` → carga el FSDP shard. `total_training_steps`
es absoluto. (Base de la segmentación de runs para el swap de rúbricas del torneo — ver diseño §4.)

## Runs largos

```bash
tmux new -s run     # sobrevive desconexiones; Ctrl+B D para detach, tmux attach -t run
```

## Setup de VM desde cero

`docs/h100-setup.md` documenta el setup de la instancia AML (archival). Para la spot actual el
driver es `scripts/spot_block1.sh`. Versiones validadas del stack: `docs/h100-setup.md` §9.
