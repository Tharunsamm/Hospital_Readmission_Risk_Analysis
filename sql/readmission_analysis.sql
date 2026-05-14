-- Hospital Readmission Risk Analysis
-- Assumes a table named `patients` with columns matching clean_readmissions.csv
-- (Load CSV into SQLite using scripts/run_sql_analysis.py)

-- 1) Total patients
SELECT COUNT(*) AS total_patients FROM patients;

-- 2) Overall readmission rate
SELECT
  ROUND(AVG(Readmitted_30_Days), 4) AS readmission_rate,
  SUM(Readmitted_30_Days) AS readmitted_count,
  COUNT(*) AS total_patients
FROM patients;

-- 3) Readmission rate by diagnosis category
SELECT
  Diagnosis_Category,
  COUNT(*) AS patients,
  ROUND(AVG(Readmitted_30_Days), 4) AS readmission_rate
FROM patients
GROUP BY Diagnosis_Category
ORDER BY readmission_rate DESC;

-- 4) Average length of stay by readmission status
SELECT
  Readmitted_30_Days,
  COUNT(*) AS patients,
  ROUND(AVG(Length_of_Stay), 2) AS avg_los,
  ROUND(AVG(Prior_Visits), 2) AS avg_prior_visits
FROM patients
GROUP BY Readmitted_30_Days;

-- 5) High-risk patients: elevated prior visits AND long length of stay
SELECT
  Patient_ID,
  Age,
  Diagnosis_Category,
  Prior_Visits,
  Length_of_Stay,
  Readmitted_30_Days
FROM patients
WHERE Prior_Visits >= 3 AND Length_of_Stay >= 7
ORDER BY Prior_Visits DESC, Length_of_Stay DESC
LIMIT 50;

-- 6) Readmission rate by insurance type
SELECT
  Insurance_Type,
  COUNT(*) AS patients,
  ROUND(AVG(Readmitted_30_Days), 4) AS readmission_rate
FROM patients
GROUP BY Insurance_Type
ORDER BY readmission_rate DESC;
