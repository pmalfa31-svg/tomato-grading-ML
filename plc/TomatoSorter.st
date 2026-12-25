(* Ripeness sorter in IEC 61131-3 Structured Text.

   Same behaviour as embedded/tomato_sorter.c. Call the block at every encoder step, and once
   for every reading taken at that step (HasReading = TRUE). *)

FUNCTION EncoderDifference : DINT
(* Signed distance A - B on the 16-bit encoder circle. *)
VAR_INPUT
    A : UINT;
    B : UINT;
END_VAR
VAR
    D : DINT;
END_VAR
    D := UINT_TO_DINT(A) - UINT_TO_DINT(B);
    IF D > 32767 THEN
        D := D - 65536;
    ELSIF D < -32768 THEN
        D := D + 65536;
    END_IF;
    EncoderDifference := D;
END_FUNCTION

FUNCTION EncoderAdd : UINT
(* A + B on the 16-bit encoder circle. *)
VAR_INPUT
    A : UINT;
    B : UINT;
END_VAR
VAR
    S : DINT;
END_VAR
    S := UINT_TO_DINT(A) + UINT_TO_DINT(B);
    IF S > 65535 THEN
        S := S - 65536;
    END_IF;
    EncoderAdd := DINT_TO_UINT(S);
END_FUNCTION

FUNCTION_BLOCK TomatoSorter
VAR_INPUT
    Reset : BOOL;                (* clears the counters, the queue and the current fruit *)
    Encoder : UINT;              (* belt encoder *)
    HasReading : BOOL;
    IR1 : UINT;
    IR2 : UINT;
    Green : UINT;
    Red : UINT;
    Blue : UINT;
    IR3 : UINT;
    Invalid : USINT;             (* 0 = reading accepted by the sensor *)
    Keep : ARRAY[0..4] OF BOOL;  (* grades that stay on the belt *)
    ValveDistance : UINT;        (* encoder counts from the sensor to the valve *)
END_VAR
VAR_OUTPUT
    ValveOpen : BOOL;
    Decided : BOOL;              (* TRUE for one call when a fruit has left the sensor *)
    Grade : INT;                 (* 0 to 4; -1 if the fruit could not be graded *)
    Redness : REAL;
    Eject : BOOL;
    Kept : UDINT;
    Ejected : UDINT;
    Missed : UDINT;              (* fruits that could not be ejected in time *)
END_VAR
VAR
    Active : BOOL;
    Low : UINT;
    High : UINT;
    SumRed : DINT;
    SumGreen : DINT;
    Count : DINT;
    Total : DINT;
    ValveFrom : UINT;
    Queued : INT;
    QueueFrom : ARRAY[0..7] OF UINT;
    QueueTo : ARRAY[0..7] OF UINT;
    I : INT;
    (* parameters: written by `tomato-grading run` *)
    EndGap : DINT := 12;
    MaxReadings : DINT := 30000;
    DarkLevel : DINT := 102;
    Threshold1 : REAL := 0.137671933;
    Threshold2 : REAL := 0.375223517;
    Threshold3 : REAL := 0.661340952;
    Threshold4 : REAL := 0.824260712;
    (* end of parameters *)
END_VAR

    Decided := FALSE;

    IF Reset THEN
        Active := FALSE;
        Queued := 0;
        Kept := 0;
        Ejected := 0;
        Missed := 0;
    END_IF;

    (* The fruit has left the sensor, or a new one begins: decide. *)
    IF Active AND (EncoderDifference(Encoder, High) > EndGap) THEN
        Active := FALSE;
        Decided := TRUE;
        Grade := -1;
        Redness := 0.0;
        Total := SumRed + SumGreen - 2 * DarkLevel * Count;
        IF (Count > 0) AND (Total > 0) THEN
            Redness := DINT_TO_REAL(SumRed - SumGreen) / DINT_TO_REAL(Total);
            Grade := 0;
            IF Redness >= Threshold1 THEN Grade := 1; END_IF;
            IF Redness >= Threshold2 THEN Grade := 2; END_IF;
            IF Redness >= Threshold3 THEN Grade := 3; END_IF;
            IF Redness >= Threshold4 THEN Grade := 4; END_IF;
        END_IF;
        Eject := TRUE;
        IF Grade >= 0 THEN
            Eject := NOT Keep[Grade];
        END_IF;
        ValveFrom := EncoderAdd(Low, ValveDistance);
        IF NOT Eject THEN
            Kept := Kept + 1;
        ELSIF (Queued < 8) AND (EncoderDifference(ValveFrom, Encoder) >= 0) THEN
            QueueFrom[Queued] := ValveFrom;
            QueueTo[Queued] := EncoderAdd(High, ValveDistance);
            Queued := Queued + 1;
            Ejected := Ejected + 1;
        ELSE
            Missed := Missed + 1;
        END_IF;
    END_IF;

    (* Add the reading to the current fruit. *)
    IF HasReading THEN
        IF NOT Active THEN
            Active := TRUE;
            Low := Encoder;
            High := Encoder;
            SumRed := 0;
            SumGreen := 0;
            Count := 0;
        END_IF;
        IF EncoderDifference(Encoder, High) > 0 THEN
            High := Encoder;
        END_IF;
        IF (Invalid = 0) AND (Count < MaxReadings) AND
           ((IR1 > 1) OR (IR2 > 1) OR (Green > 1) OR (Red > 1) OR (Blue > 1) OR (IR3 > 1)) THEN
            SumRed := SumRed + UINT_TO_DINT(Red);
            SumGreen := SumGreen + UINT_TO_DINT(Green);
            Count := Count + 1;
        END_IF;
    END_IF;

    (* Open the valve while an ejected fruit is in front of it. *)
    ValveOpen := FALSE;
    IF Queued > 0 THEN
        IF EncoderDifference(Encoder, QueueTo[0]) > 0 THEN
            Queued := Queued - 1;
            FOR I := 0 TO 6 DO
                QueueFrom[I] := QueueFrom[I + 1];
                QueueTo[I] := QueueTo[I + 1];
            END_FOR;
        END_IF;
    END_IF;
    IF Queued > 0 THEN
        ValveOpen := EncoderDifference(Encoder, QueueFrom[0]) >= 0;
    END_IF;
END_FUNCTION_BLOCK
