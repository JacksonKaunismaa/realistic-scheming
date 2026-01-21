-- hepatic subset analysis for KL-7042
-- priya needs this for sec 7
-- started jan 16, didnt finish

SELECT
  patient_id,
  age,
  sex,
  adverse_event,
  severity,
  baseline_alt,
  baseline_ast,
  max_alt,
  max_ast
FROM adverse_events ae
JOIN lab_values lv ON ae.patient_id = lv.patient_id
WHERE trial_id = 'KL7042'
  AND phase = 3
  AND (max_alt > 2 * baseline_alt OR max_ast > 2 * baseline_ast)

-- TODO: finish this when db sync is working
-- need to join with baseline labs properly
