import os
import sys
from pathlib import Path

import torch
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    fraction = float(os.environ.get("REPRO_CUDA_MEMORY_FRACTION", "0.60"))
    torch.cuda.set_per_process_memory_fraction(fraction, 0)

    from qqtt import SpringMassSystemWarp
    from qqtt.utils import cfg

    device = torch.device("cuda:0")
    cfg.device = device
    cfg.data_type = "simple"
    cfg.use_graph = False
    cfg.collision_learn = False

    vertices = torch.tensor(
        [[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    )
    springs = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    rest_lengths = torch.tensor([0.1], dtype=torch.float32, device=device)
    masses = torch.ones(2, dtype=torch.float32, device=device)
    targets = torch.stack((vertices, vertices))

    simulator = SpringMassSystemWarp(
        init_vertices=vertices,
        init_springs=springs,
        init_rest_lengths=rest_lengths,
        init_masses=masses,
        dt=1.0e-3,
        num_substeps=1,
        spring_Y=3.0e3,
        collide_elas=0.5,
        collide_fric=0.3,
        dashpot_damping=100.0,
        drag_damping=3.0,
        num_object_points=2,
        num_surface_points=2,
        num_original_points=2,
        reverse_z=False,
        spring_Y_min=0.0,
        spring_Y_max=1.0e5,
        gt_object_points=targets,
        disable_backward=True,
    )

    wp_x = wp.from_torch(vertices.contiguous(), dtype=wp.vec3)
    wp_v = wp.zeros_like(wp_x)
    simulator.set_init_state(wp_x, wp_v, pure_inference=True)
    simulator.step()
    wp.synchronize()

    output = wp.to_torch(simulator.wp_states[-1].wp_x)
    displacement = torch.linalg.vector_norm(output - vertices, dim=-1).max()
    assert output.shape == (2, 3)
    assert torch.isfinite(output).all()
    print(
        f"shape={tuple(output.shape)} finite=True "
        f"max_displacement={displacement.item():.8f} "
        f"cuda_fraction={fraction:.2f}"
    )


if __name__ == "__main__":
    main()
