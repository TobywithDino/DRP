#!/bin/bash

model_name=$1
# echo $model_name
# python run.py --data MathVision --model $model_name --api-nproc 16 --reuse

# python run.py --data HallusionBench  --model $model_name --api-nproc 16  --reuse

python run.py --data LogicVista  --model $model_name --api-nproc 16  --reuse

python run.py --data MathVerse_MINI_Vision_Only  --model $model_name --api-nproc 16  --reuse

python run.py --data MathVision --model $model_name --api-nproc 16 --reuse

# python run.py --data WeMath  --model $model_name --api-nproc 16  --reuse

# python run.py --data MathVista_MINI  --model $model_name --api-nproc 16  --reuse

# python run.py --data MM-Math  --model $model_name --api-nproc 16  --reuse
 
# python run.py --data OlympiadBench  --model $model_name --api-nproc 16  --reuse
