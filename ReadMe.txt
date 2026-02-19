Devo assolutamente far notare come il workflow da tflite (per poi arrivare a .espdl) sia astruso ed è facile non riuscire ad avere un modello espdl funzionante.
Passerò ad un altra modalità, ovvero quella di creare il modello espdl a partire da torch e quello tflite con keras.

Aggiungere anche che gli operatori che vanno aggiunti con resolver.nome_operatore();
vanno spesso trovati a tentativi (almeno è quello che faccio io) e non è molto comodo.

la modalità auto mi runna sempre in single core non so perchè ma funziona così, qunidi nel file di test cpp di espdl toglierò la modalità auto dal benchmarks

=====================
SPIEGAZIONE DIRECTORY
=====================

- dl-benchmarks e tflite-benchmarks sono le cartelle idf dove runno i modelli

- le cartelle con nomi di reti neurali contengono gli script per generare e quantizzare i modelli


- Ci sono un po' di cartelle nascoste con il "." poichè sono tentativi vecchi e meno puliti di quelli disponibili ora
  C'è però qualche script di quantizzazione e altri script che potrebbero tornare utili dentro quelle cartelle




  domanda nelle bozze:
  quindi lo script di generazione espdl (versione inziiale 0) e lo script di generazione tflite (versione iniziale 0) non erano equi, ovvero in una c'era la softmax e nell'altro e no.
  Inoltre la softmax non bastava togliera facendo così: ...
  "in questo caso mi sto  riferendo allo script di mobilenetv1, che ha piu di una versione, perchè la softmax veniva rotta dai pesi casuali in tflm. Ho fatto uno script per risolvere togliendo la softmax (il modo in cui viene tolta è ambiguo rispetto agli script di mobilenetv2, che non contengono la softmax) .
  Guardando gli script espdl invece in quello versione 0 non c'era proprio la softmax fin dall'inizio, allora mi chiedo che cazzo di script sono questi.
  Mobilenetv1 ci sta rifarlo un attimo con piu attenzione!!!

