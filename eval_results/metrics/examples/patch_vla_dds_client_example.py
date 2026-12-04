"""Minimal instrumentation for Fabian's vla_dds_client.py.

This file is an insertion example, not a replacement for the existing client.
"""

# Add near the imports:
from group2_eval.integrations import InferenceTimer, JsonTelemetryChannel

# Create once after argument parsing/model loading:
telemetry = JsonTelemetryChannel(
    name="group2_vla_telemetry",
    size=8192,
    create=True,
)

# Replace only the direct model inference line with this wrapper:
#
# OLD:
# normalized_actions = model.predict_action(model_input)
#
# NEW:
with InferenceTimer(
    telemetry,
    model_name="UnifoLM-Group2",
    instruction=args.instruction,
) as inference_timer:
    normalized_actions = model.predict_action(model_input)

    # Record diagnostic metadata without changing the model output.
    shape = getattr(normalized_actions, "shape", None)
    chunk_size = int(shape[0]) if shape is not None and len(shape) >= 2 else 1
    action_dim = int(shape[-1]) if shape is not None and len(shape) >= 1 else None
    inference_timer.add(
        action_chunk_size=chunk_size,
        action_dim=action_dim,
        device=str(args.device),
        checkpoint=str(args.ckpt_path),
    )

# Continue with the original action selection and dds_robot_cmd publication.
# Do not alter the robot control path for the first benchmark.

# During normal shutdown:
telemetry.close(unlink=True)
