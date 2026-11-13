# Crazyflie Tunability Policy

The agent may tune the **controller/loss design** of the fixed PBC/MJX workflow.
The agent may not tune the **benchmark, task, data distribution, disturbance distribution, validation/test protocol, controller family, or stability-preserving structure**.

This document is part of the `crazyflie` task contract and applies to the four-drone medium benchmark, `crazyflies4_medium`. Permissions below describe the current contract. A change to those permissions requires an explicit contract revision, not an inferred exception during candidate tuning. Changes to the physical task or evaluation protocol require a new campaign.

## Legend

| Status                | Meaning                                                    |
| --------------------- | ---------------------------------------------------------- |
| **Tunable**     | May be changed by the agent.                               |
| **Not tunable** | Must remain fixed.                                         |
| **Frozen**      | Must remain fixed at the stated value.                     |

## Tunable: controller and loss design

### Robust objective selection

| Quantity                   | Role                                         | Status      |
| -------------------------- | -------------------------------------------- | ----------- |
| `objective = "mean"`       | Selects empirical mean rollout cost.       | Tunable |
| `objective = "cvar"`       | Selects the exact empirical CVaR over the full design set. | Tunable |
| `objective = "softmax"`    | Selects the log-mean-exp worst-case surrogate. | Tunable |
| `objective = "worst_case"` | Selects maximum sampled rollout cost.     | Tunable |
| Adding or modifying objective implementation logic | Changes the reducer/dispatch in the backend. | Not tunable |

### Robust objective parameters

| Quantity             | Role                                      | Status                              |
| -------------------- | ----------------------------------------- | ----------------------------------- |
| `cvar_alpha`         | Tail probability for `objective="cvar"`; in `(0, 1)`. | Tunable |
| `softmax_beta`       | Positive inverse temperature for `objective="softmax"`. | Tunable |

Each objective parameter affects only its associated objective. Selecting an existing objective does not authorize editing its implementation.

### Controller architecture and initialization

| Quantity                     | Role                                      | Status      |
| ---------------------------- | ----------------------------------------- | ----------- |
| `n_xi`                     | Sets the REN recurrent state dimension.   | Tunable     |
| `l`                        | Sets the REN activation block width.      | Tunable     |
| `std_ini_param`              | Scales initial random `PsiU` matrices.    | Tunable     |
| `PsiU.epsilon`               | Regularizes constrained REN matrices.     | Not tunable |
| `zero_nominal_prediction`    | Changes whether the nominal prediction is zeroed. | Not tunable |

### Controller gains and output shaping

| Quantity                      | Role                                       | Status                                  |
| ----------------------------- | ------------------------------------------ | --------------------------------------- |
| `output_amplification`        | Scales the `PsiU` correction output.       | Tunable                                 |
| `psi_u_inner_output_gain`     | Scales the raw output inside `PsiU`.       | Tunable                                 |
| `pre_stab_kp_xy`              | Prestabilizer XY error-to-tilt gain.       | Tunable                                 |
| `pre_stab_kd_xy`              | Prestabilizer XY velocity damping.         | Tunable                                 |
| `pre_stab_kp_z`               | Prestabilizer Z error-to-thrust gain.      | Tunable                                 |
| `pre_stab_kd_z`               | Prestabilizer Z velocity damping.          | Tunable                                 |
| `pre_stab_max_tilt`           | Clips prestabilizer roll/pitch commands.   | Tunable                                 |
| `pre_stab_max_thrust_delta`   | Clips prestabilizer thrust delta.          | Tunable                                 |
| `pre_stab_kp_yaw`             | Maps yaw error to the prestabilizer yaw-rate command. | Tunable |
| `pre_stab_max_yaw_rate`       | Limits the prestabilizer yaw-rate command. | Tunable |
| `pre_stab_K`                  | Fixed at `0.05`; zero disables the prestabilizer. | Not tunable |
| `roll_kp`                     | Maps roll command error to mixer torque.   | Tunable                                 |
| `roll_kd`                     | Maps roll rate to mixer damping.           | Tunable                                 |
| `pitch_kp`                    | Maps pitch command error to mixer torque.  | Tunable                                 |
| `pitch_kd`                    | Maps pitch rate to mixer damping.          | Tunable                                 |
| `yaw_rate_kp`                 | Maps yaw-rate error to mixer torque.       | Tunable                                 |
| `control_squash`              | Fixed to `true`: tanh squash.             | Not tunable |
| `control_margin`              | Shrinks policy bounds before squash; in `[0, 1)`. | Tunable |

The medium task uses `quadrotor_position` with explicit axis gains. Positive changes to `pre_stab_K` do not tune those gains; setting it to zero bypasses the prestabilizer. Tune the dedicated gains instead. Preserving the controller structure and passing numerical checks do not establish stability for every gain choice.

### Controller input conditioning

| Quantity                          | Role                                      | Status  |
| --------------------------------- | ----------------------------------------- | ------- |
| `controller_input_scales.imc_residual` | Sets the existing IMC residual block's scale. | Tunable |
| `controller_input_clips.imc_residual`  | Sets the existing IMC residual block's clip. | Tunable |
| `controller_input_clip`           | Clips the concatenated REN input.         | Tunable |

The fixed medium configuration contains only the `imc_residual` input block. Do not add input blocks. Input scales must be finite; block clips are positive or `None`, and `controller_input_clip` is positive.

### Loss weights

| Quantity                    | Role                                      | Status                       |
| --------------------------- | ----------------------------------------- | ---------------------------- |
| `loss_weights.*` | Multiplies existing JSON cost terms.      | Tunable                      |
| `loss_weights.state_l2_terminal` | Weights terminal JSON state tracking.     | Tunable                      |
| `loss_weights.control_l2_running` | Weights quadratic policy-control effort.  | Tunable                      |
| `q_diag_per_entity`         | Weights state coordinates inside `state_l2`. | Tunable as loss shaping only |
| `alpha_terminal`            | Adds extra terminal state-tracking loss.  | Tunable                      |

### Feedback-derived diagnostics and proxies

One-off diagnostics requested by the human may be produced from archived validation data and saved under `evidence/ad_hoc/` without extension registration. They do not alter the standard evaluation protocol or training loss.

Recurring evidence additions require a registered extension grounded in confirmed human feedback. A trainable proxy additionally requires an explicit contract revision identifying its implementation, editable weight and permitted code changes. Registration records permission; it does not implement a metric or loss, change protected code permissions by itself, or make an unsupported parameter usable. No additional trainable proxy is defined by this policy.

| Surface | Rule |
| ------- | ---- |
| Human-requested one-off diagnostic | Allowed from archived validation data; no registration required |
| Recurring supplementary evidence | Implement only the scope specified by the registered extension |
| New trainable proxy | Not tunable under the current contract |
| Fixed validation measurements, thresholds or held-out protocol | Not tunable |

## Optimizer and training mechanics

| Quantity                    | Role                                      | Status      |
| --------------------------- | ----------------------------------------- | ----------- |
| `learning_rate`             | Adam optimizer step size.                 | Tunable     |
| `grad_clip_norm`            | Global-norm gradient clip threshold.      | Tunable     |
| `epochs`                    | Nonbinding ceiling, fixed at 1,000,000.     | Frozen |
| `batch_size`                | Rollouts per optimizer microbatch.        | Tunable |
| `grad_accum_steps`          | Microbatches accumulated per optimizer update. | Tunable |
| `early_stopping_epsilon`    | Disabled: must remain null.                | Frozen |
| `early_stopping_patience`   | `6`; inactive while early stopping is disabled. | Frozen |

Epochs, batch size, accumulation steps, patience and REN dimensions must be positive integers. Learning rate is positive; clipping norm is non-negative; early-stopping epsilon must remain null. Loss weights and the 13 state-tracking diagonal entries are finite and non-negative. Candidate settings must pass the existing configuration checks without changing those checks. Training settings do not change the fixed sample counts, seeds, validation cadence or 7,200-second training budget per fold.

## Not tunable: benchmark, task, data, and protocol

### Benchmark selection and physical model

| Quantity                          | Status      |
| --------------------------------- | ----------- |
| Entire MJCF model                 | Not tunable |
| `xml_path`                      | Not tunable |
| `sys_model`                     | Not tunable |
| `system_config_path`            | Not tunable |
| `n_agents`                      | Not tunable |
| `dof_per_entity`                | Not tunable |
| `qpos_dim_per_entity`           | Not tunable |
| `qvel_dim_per_entity`           | Not tunable |
| `controls_per_entity`           | Not tunable |
| `position_indices`              | Not tunable |
| `quaternion_indices_per_entity` | Not tunable |
| State/action labels               | Not tunable |
| `qpos_idx`                      | Not tunable |
| `qvel_idx`                      | Not tunable |

### Actuation and control interface semantics

| Quantity                    | Status      |
| --------------------------- | ----------- |
| `policy_control_low`      | Not tunable |
| `policy_control_high`     | Not tunable |
| `control_interface.type`  | Not tunable |
| `arm_length`              | Not tunable |
| `yaw_reaction_coeff`      | Not tunable |
| `rotor_min`               | Not tunable |
| `rotor_max`               | Not tunable |
| Mixer`quaternion_indices` | Not tunable |
| Mixer`omega_indices`      | Not tunable |
| `control_center`          | Not tunable |
| `pre_stab_mode`           | Not tunable |
| `use_sp`                  | Not tunable |

### Initial conditions, physical targets, horizon, and disturbances

Physical targets such as `xbar` are fixed. Human behavioral preferences and priorities may be revised through the versioned goal-update procedure in `PROGRAM.md`; they are not candidate tuning parameters.

| Quantity                       | Status      |
| ------------------------------ | ----------- |
| `x0`                         | Not tunable |
| `xbar`                       | Not tunable |
| `init_noise_mask_per_entity` | Not tunable |
| `std_ini`                    | Not tunable |
| `t_end`                      | Not tunable |
| `qvel_disturbance`           | Not tunable |

### Safety geometry, constraints, and obstacles

| Quantity                                      | Status      |
| --------------------------------------------- | ----------- |
| `min_dist`                                  | Not tunable |
| `agent_radius`                              | Not tunable |
| `collision_security_margin`                 | Not tunable |
| `bounds`                                    | Not tunable |
| `obstacles`                                 | Not tunable |
| `box_obstacles`                             | Not tunable |
| `obstacle_threshold_per_agent`              | Not tunable |
| `pairwise_distance_barrier.params.min_dist` | Not tunable |

### Controller information access and task semantics

| Quantity                                    | Status      |
| ------------------------------------------- | ----------- |
| `task.controller_inputs[*].type`          | Not tunable |
| `task.controller_inputs[*].params.target` | Not tunable |
| `task.controller_inputs[*].params.sign`   | Not tunable |
| Adding`task.controller_inputs` blocks     | Not tunable |
| Removing`task.controller_inputs` blocks   | Not tunable |
| Adding`task.cost_terms`                   | Not tunable |
| Removing`task.cost_terms`                 | Not tunable |
| Retyping`task.cost_terms`                 | Not tunable |

### Sampling, validation, and testing protocol

| Quantity                                     | Status      |
| -------------------------------------------- | ----------- |
| `seed`                                     | Not tunable |
| `n_train`                                  | Not tunable |
| `n_valid`                                  | Not tunable |
| `validation_period`                        | Not tunable |
| `resample_train_batch`                     | Not tunable |
| `task.metrics`                             | Not tunable |
| Evaluation`n_rollouts`                     | Not tunable |
| Evaluation`eval_batch_size`                | Not tunable |
| Evaluation`seed`                           | Not tunable |
| Evaluation overrides                         | Not tunable |
| Validation scoring, evidence selection and guardrail logic | Not tunable |
| `prepare.py` | Not tunable |
| `test.py`    | Not tunable |

## Agent adaptation surfaces

| File or surface                            | Status                                        |
| ------------------------------------------ | --------------------------------------------- |
| `config/candidate_config.yaml` | Tunable — the sole candidate surface |
| `model.py` | Not tunable — protected schema, validation, and materialization code |
| `train.py` | Not tunable |
| Reimplementing dynamics                    | Not tunable                                   |
| Replacing MJX rollouts                     | Not tunable                                   |
| Replacing the controller family            | Not tunable                                   |
| Adding a separate learned dynamics model   | Not tunable                                   |
| Changing the benchmark sampling protocol   | Not tunable                                   |

Editing `config/candidate_config.yaml` is limited to the candidate settings and training mechanics listed above. It does not authorize changing embedded scoring, candidate validation, guardrails, evidence selection, archiving or incumbent decisions.
