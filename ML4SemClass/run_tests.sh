#!/usr/bin/env bash

## Random Forest
echo -e "starting test run: for Random Forest\n\n"
python rf.py train --char-ngram-max 3 --max-depth 30 --min-samples-leaf 8 \
  --class-weight none --n-estimators 10 \
  --cache-dir cache/rf_test --model models/rf_test.joblib 2>&1 | tee logs/rf_test.log
echo -e "\n\n=========================================\n\n"

## Logistic Regression
echo -e "starting test run: for Logistic Regression\n\n"
python lr.py train --scheme ovr multinomial --C 10 --class-weight none --char-ngram-max 4 \
  --cache-dir cache/logreg_test --model models/logreg_test.joblib 2>&1 | tee logs/lr_test.log
echo -e "\n\n=========================================\n\n"

## Neural Network
echo -e "starting test run: for Neural Network\n\n"
python nn.py train --hidden 256 --dropout 0.2 --char-ngram-max 4 --max-epochs 3
  --cache-dir cache/nn_test --model models/nn_test.joblib 2>&1 | tee logs/nn_test.log
echo -e "\n\n=========================================\n\n"

## Support Vector Machine
echo -e "starting test run: for Support Vector Machine\n\n"
python svm.py train --C 1 --class-weight none balanced --char-ngram-max 4
  --cache-dir cache/svm_test --model models/svm_test.joblib 2>&1 | tee logs/svm_test.log
echo -e "\n\n=========================================\n\n"

## XGBoost
echo -e "starting test run: for XGBoost\n\n"
python xgb.py train --max-depth 4 --learning-rate 0.3 --colsample 1.0 --min-child-weight 1 \
  --char-ngram-max 4 --max-rounds 10
  --cache-dir cache/xgb_test --model models/xgb_test.joblib 2>&1 | tee logs/xgb_test.log
echo -e "\n\n=========================================\n\n"
