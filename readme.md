## ETL Data
https://etlcdb.db.aist.go.jp/

## Train
```powershell
python train_etl1_pytorch.py `
    --data-dir ".\ETL1" `
    --epochs 15 `
    --batch-size 128 `
    --output-dir ".\etl1_model"
```
  
## Predict
```powershell
python .\predict_etl1.py `
    --model ".\etl1_model\best_etl1_cnn.pt" `
    --image ".\test_character_Q.png" `
    --top-k 5
```

There're several test images in `\test_images`

## How to unpack ETL data
```powershell
2..13 | ForEach-Object {        
>>     python unpack.py ".\ETL1\ETL1C_$($_.ToString('00'))"
>> }                                              
                         
```