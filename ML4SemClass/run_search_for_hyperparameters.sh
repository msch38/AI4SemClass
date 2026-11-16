#!/usr/bin/env bash


##############################
##    Logistic Regression   ##
##############################

## Stufe 1a: One-vs-Rest breit (schnell, parallel)
python lr.py train \
  --scheme ovr \
  --C 1 3 10 30 100 \
  --class-weight none balanced \
  --char-ngram-max 3 4 5 6 \
  --model models/lr_stufe1a.joblib \
  2>&1 | tee logs/lr_stufe1a.log

## Stufe 1b: multinomial gezielt (langsam, ein Kern), z. B. um das beste C herum mit anderen Best-Werten aus 1a
python lr.py train \
  --scheme multinomial \
  --C 1 3 10 30 100 \
  --class-weight none \
  --char-ngram-max 4 \
  --min-df 2 --char-ngram-min 2 --word-ngram-max 2 \
  --model models/lr_stufe1b.joblib \
  2>&1 | tee logs/lr_stufe1b.log

## Stufe 2a ovr (falls ovr in 1 gewonnen hat; C fest und sonst beste Werte + Nachbarn)
python lr.py train \
  --scheme ovr \
  --C 3 \
  --class-weight none \
  --char-ngram-max 3 4 5 6 \
  --char-ngram-min 1 2 3 \
  --word-ngram-max 1 2 3 \
  --min-df 1 2 3 \
  --analyzer char_wb char \
  --model models/lr_stufe2a_ovr.joblib \
  2>&1 | tee logs/lr_stufe2a_ovr.log

## Stufe 2a multinomial (fall multinomial in 1 gewonnen hat; C fest und sonst beste Werte allein (wegen Rechenzeit))
python lr.py train \
  --scheme multinomial \
  --C 3 \
  --class-weight none \
  --char-ngram-max 5 \
  --char-ngram-min 2 \
  --word-ngram-max 2 3 \
  --min-df 1 2 \
  --analyzer char_wb char \
  --model models/lr_stufe2a_multinomial.joblib \
  2>&1 | tee logs/lr_stufe2a_multinomial.log

# finales Modell (Bestwerte aus 2a; Nachbarn von C, Suchergebnisse kommen aus dem Cache; falls Rand von C erreicht wird, verfeinern)
python lr.py train \
  --scheme _SIEGER_AUS_STUFE1_ \
  --C 1 2 3 4 5 \
  --class-weight none \
  --char-ngram-max 5 \
  --char-ngram-min 2 \
  --word-ngram-max 3 \
  --min-df 2 \
  --analyzer char \
  --refit-train-val \
  --model models/lr_final.joblib \
  2>&1 | tee logs/lr_final.log



##############################
##  Random Forest           ##
##############################

python rf.py train \
    --char-ngram-max 3 4 5 \
    --min-df 2 3 5 \
    --max-features sqrt log2 \
    --max-depth none 50 100 \
    --min-samples-leaf 1 2 4 \
    --class-weight none balanced balanced_subsample \
    --n-estimators 200 \
    --model models/rf_stufe1.joblib \
    --refit-train-val \
    2>&1 | tee logs/rf_stufe1.log

# Final: Beste Werte aus Stufe 1 (sofern nicht Rand!)
# Obacht: --max-trees 400 würde schon ca. 90GB RAM benötigen!
 python rf.py train \
    --char-ngram-max _C_ \
    --min-df _MDF_NACHBARN_ \
    --max-features _MF_VERFEINERT_ \
    --max-depth none \
    --min-samples-leaf 1 \
    --class-weight none \
    --auto-trees \
    --tree-step 50 \
    --max-trees 400 \
    --patience 2 \
    --refit-train-val \
    --model models/rf_final.joblib \
    2>&1 | tee logs/rf_final.log


    Platzhalter	Sieger in Lauf 1	Werte für Lauf 2
_C_	3 / 4 / 5	3 / 4 / 5 6
_MDF_	2	2 3
	5	4 5 7
_MF_	sqrt	sqrt plus ganze Zahlen um √N, z. B. bei √N ≈ 450: sqrt 250 900
	log2	log2 plus Werte zwischen log₂N und √N, z. B. log2 50 150
_DEPTH_	none	none
	50	30 50 80
_LEAF_	1	1
	2	2 3
_CW_	Sieger	nur den Sieger


##############################
##    SVM                   ##
##############################

## Stufe 1
python svm.py train \
  --C 0.03 0.1 0.3 1 3 10 \
  --class-weight none balanced \
  --char-ngram-max 3 4 5 6 \
  --refit-train-val \
  2>&1 | tee logs/svm_stufe1.log

#Angenommen, Stufe 1 liefert als Bestes C=1, cw=none, char_ngram_max=5
#
#Stufe 2: Merkmale verfeinern (C und class_weight fest):
#
python svm.py train \
  --C 1 \
  --class-weight none \
  --char-ngram-max 4 5 6 \
  --char-ngram-min 1 2 3 \
  --word-ngram-max 1 2 3 \
  --min-df 1 2 3 \
  --analyzer char_wb char \
   2>&1 | tee logs/svm_stufe2.log


# Final (wenn C nicht am Rand liegt): C für die besten Merkmale fein nachlegen, Rest aus Bestwerten von Stufe 2:
# Falls also C 0.1 war:
python svm.py train \
  --C 0.03 0.05 0.07 0.1 0.14 0.2 0.25 0.3 \
  --class-weight none \
  --char-ngram-max 5 \
  --char-ngram-min 2 \
  --word-ngram-max 3 \
  --min-df 2 \
  --analyzer char \
  --refit-train-val \
  --model models/svm_final.joblib \
  2>&1 | tee logs/svm_final.log

# Bereits gerechnete Kombinationen kommen jeweils aus dem Cache.
# Denk an die Rauschgrenze: Unterschiede unter ~0,01 sind keine echten Verbesserungen. Liegen mehrere Konfigurationen so dicht beieinander, ist die einfachere (weniger Merkmale) meist die bessere Wahl.


##############################
##    Neuronales Netz    ##
##############################

# Stufe 1
python nn.py train \
  --hidden 100 256 512 1024 1500 \
  --dropout 0.2 0.3 0.4 0.5 0.6 \
  --learning-rate 0.0075 0.001 0.005 0.0001 \
  --batch-size 256 512 768 1024 \
  --char-ngram-max 3 4 5 6 \
   2>&1 | tee logs/nn.log

# Stufe 2 (Bestwerte aus Stufe 1 und ggf. Nachbarn wenn Rand)
# Aufruf wie in Stufe 1, mit Bestwerten und Nachbarn (Ausnahme: Dropout ohne Nachbar)

python nn.py train \
  --hidden 512 \
  --dropout 0.4 0.5 0.6 \
  --learning-rate 1e-3 2e-3 3e-3 \
  --char-ngram-max 5 \
  --refit-train-val \
  --model models/nn_final.joblib \
  2>&1 | tee logs/nn_final.log


##############################
##    XGBoost               ##
##############################

## Stufe 1
python xgb.py train \
  --char-ngram-max 4 5 \
  --max-depth 4 6 8 \
  --min-child-weight 1 5 \
  --learning-rate 0.2 \
  --colsample 1.0 \
  --subsample 1.0 \
  --reg-lambda 1 \
  --reg-alpha 0 \
  --class-weight none balanced \
  --model models/xgb_stufe1.joblib \
  2>&1 | tee logs/xgb_stufe1.log
  # falls Sieger am Rand liegt, mit Nachbarn neu durchlaufen lassen

## Stufe 2
python xgb.py train \
  --char-ngram-max _C_ \
  --max-depth _DEPTH_ \
  --min-child-weight _MCW_ \
  --learning-rate 0.2 \
  --colsample 0.3 0.6 1.0 \
  --subsample 0.7 0.85 1.0 \
  --reg-lambda 1 \
  --reg-alpha 0 \
  --class-weight _CW_ \
  --model models/xgb_stufe2.joblib \
  2>&1 | tee logs/xgb_stufe2.log

# Stufe 3
python xgb.py train \
  --char-ngram-max _C_ \
  --max-depth _DEPTH_ \
  --min-child-weight _MCW_ \
  --learning-rate 0.2 \
  --colsample _CS_ \
  --subsample _SS_ \
  --reg-lambda 1 5 10 \
  --reg-alpha 0 0.1 1 \
  --class-weight _CW_ \
  --model models/xgb_stufe3.joblib \
  2>&1 | tee logs/xgb_stufe3.log

# Final
python xgb.py train \
  --char-ngram-max _C_ \
  --max-depth _DEPTH_ \
  --min-child-weight _MCW_ \
  --learning-rate 0.05 0.1 0.2 \
  --colsample _CS_ \
  --subsample _SS_ \
  --reg-lambda _L2_ \
  --reg-alpha _L1_ \
  --class-weight _CW_ \
  --max-rounds 2000 \
  --early-stopping 50 \
  --refit-train-val \
  --model models/xgb_final.joblib \
  2>&1 | tee logs/xgb_final.log

