# Support Request Router

A Java web service that reads a customer's message, picks one of 77 topics and one of six support teams, and says whether the message can be sent on automatically or should be read by a person. The model is trained in Python with PyTorch; Java runs it on its own, with no Python needed.

## Use it

    mvn package
    java -jar target/router.jar          # needs Java 17 or newer, listens on port 8080

    curl -X POST localhost:8080/route -H "Content-Type: application/json" -d '{"text":"My card was charged twice for one purchase"}'
    {"topic":"transaction_charged_twice","team":"Card payments","confidence":0.94,"automatic":true}

`GET /health` shows that the service is up. Set `PORT` or `MODEL_DIR` to change the defaults.

## Guide for support staff

- `automatic: true` means the model was confident enough. About 1 in 40 of these still gets the wrong topic, usually a closely related one, so a wrong ticket should be easy to pass on.
- `automatic: false` means a person should read it. This is normal for vague messages ("it is not working") and for anything that is not about banking.
- The confidence number is for sorting, not a promise. 0.94 does not mean 94 in 100.
- Do not use it for urgent safety or fraud decisions. Lost card messages should also have a direct button in the app.
- Message text is never written to the log.

## Train it again

    pip install -r requirements.txt
    python python/prepare_vectors.py en_core_web_md-3.8.0-py3-none-any.whl
    python python/train.py                # about four minutes on two cores
    mvn package                           # checks that Java and Python give the same answers

Put these files in `data/` first: `banking_train.csv` and `banking_test.csv` (BANKING77, PolyAI, CC BY 4.0, github.com/PolyAI-LDN/task-specific-datasets), and `clinc_data_full.json` (`data_full.json` from CLINC150, CC BY 3.0, github.com/clinc/oos-eval). Word vectors come from spaCy's en_core_web_md (MIT).
