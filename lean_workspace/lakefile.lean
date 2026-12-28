import Lake
open Lake DSL

package «neurox_workspace» where
  -- add package configuration options here

-- Optional: uncomment to enable Mathlib4 for formal analysis and physics proofs.
-- require mathlib from git
--   "https://github.com/leanprover-community/mathlib4.git" @ "v4.15.0"

@[default_target]
lean_lib «NeuroxWorkspace» where
  -- add library configuration options here
