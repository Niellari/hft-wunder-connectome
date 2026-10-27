# Исторические и паттернные признаки

Исторические признаки T03_LOCAL, T05_HAAR и T09_RECURRENCE дали небольшие точечные изменения относительно F2-B (+0.00144, +0.00274 и +0.00136), но кластерные интервалы включают ноль. Контроль T09_SHUFFLED показал +0.00500, поэтому вывод о полезности T09 недостоверен.

Паттернные варианты тоже не дали устойчивого выигрыша: T04_LEADLAG −0.012, T08_MOTIFS −0.00875; остальные контроли близки к baseline. Детали: [`temporal-history-features`](../experiments/temporal-history-features/) и [`temporal-pattern-features`](../experiments/temporal-pattern-features/).
