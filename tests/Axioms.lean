import Lean
import Quantization

open Lean
#print axioms Quantization.half_count_shifted
#print axioms Quantization.Probes.witness_sound
#print axioms Quantization.Probes.byte_accept
#print axioms Quantization.Probes.flag_accept
#print axioms Quantization.Probes.half_bytes
#print axioms Quantization.Probes.half_flags
#print axioms Quantization.ArgMax.robust_iff
#print axioms Quantization.ArgMax.audit_spec
#print axioms Quantization.ArgMax.robust_same
#print axioms Quantization.ArgMax.tally_balanced
#print axioms Quantization.ArgMax.mem_changedPairs
#print axioms Quantization.ArgMax.changedPairs_count
#print axioms Quantization.Params.accept_iff
#print axioms Quantization.Measured.mem_differences
#print axioms Quantization.Measured.solution_of_table
#print axioms Quantization.Measured.word_matches
#print axioms Quantization.Measured.conflict_sound
#print axioms Quantization.Measured.Trace.coverage
#print axioms Quantization.Measured.Trace.word_at
#print axioms Quantization.Measured.Trace.impossible
#print axioms Quantization.Params.repaired_eq
#print axioms Quantization.wordScale32_exact
#print axioms Quantization.roundoff_eq
#print axioms Quantization.RvvPipeline.mismatch_with_flag
#print axioms Quantization.RvvPipeline.repair_preserves_flag
#print axioms Quantization.RvvPipeline.accept_iff
#print axioms Quantization.RvvPipeline.flagCase_verdict
#print axioms Quantization.RvvPipeline.ma_witness
#print axioms Quantization.RvvPipeline.policy_safe_iff

-- Scan the imported project modules, including private declarations and
-- dependencies of definitions. Unused *public* axioms must fail the scan too.
run_cmd do
  let env ← getEnv
  let mut count : Nat := 0
  for (name, _) in env.constants.toList do
    let some idx := env.getModuleIdxFor? name | continue
    if (`Quantization).isPrefixOf env.header.moduleNames[idx.toNat]! then
      let axioms ← Lean.collectAxioms name
      for ax in axioms do
        unless [``propext, ``Classical.choice, ``Quot.sound].contains ax do
          throwError "disallowed axiom {ax} in {name}"
      count := count + 1
  if count == 0 then throwError "no project declarations inspected"
  logInfo m!"Axiom allowlist passed for {count} declarations (including generated names)"

#print axioms Quantization.QAxis.Layout.Valid.coverage
#print axioms Quantization.QAxis.Plan.aligned_iff
#print axioms Quantization.QAxis.Trace.sound
#print axioms Quantization.QAxis.Trace.check_iff
