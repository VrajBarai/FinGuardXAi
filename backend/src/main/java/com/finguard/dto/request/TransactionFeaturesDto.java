package com.finguard.dto.request;

import com.fasterxml.jackson.annotation.JsonIgnore;
import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;
import jakarta.validation.constraints.AssertTrue;
import jakarta.validation.constraints.DecimalMin;
import jakarta.validation.constraints.NotNull;
import java.util.Objects;
import java.util.stream.Stream;

/**
 * DTO capturing the exact 30 feature columns of the credit card fraud benchmark.
 *
 * Rejects extra fields (e.g. ground truth 'Class') via ignoreUnknown = false.
 * Rejects missing fields via @NotNull constraints.
 * Rejects non-finite values (NaN and Infinity) via isFiniteNumeric validation.
 * Rejects negative values for Time and Amount via @DecimalMin constraints.
 */
@JsonIgnoreProperties(ignoreUnknown = false)
public class TransactionFeaturesDto {

    @NotNull(message = "Field 'Time' is required")
    @DecimalMin(value = "0.0", message = "Field 'Time' must be greater than or equal to 0.0")
    @JsonProperty("Time")
    private Double time;

    @NotNull(message = "Field 'V1' is required")
    @JsonProperty("V1")
    private Double v1;

    @NotNull(message = "Field 'V2' is required")
    @JsonProperty("V2")
    private Double v2;

    @NotNull(message = "Field 'V3' is required")
    @JsonProperty("V3")
    private Double v3;

    @NotNull(message = "Field 'V4' is required")
    @JsonProperty("V4")
    private Double v4;

    @NotNull(message = "Field 'V5' is required")
    @JsonProperty("V5")
    private Double v5;

    @NotNull(message = "Field 'V6' is required")
    @JsonProperty("V6")
    private Double v6;

    @NotNull(message = "Field 'V7' is required")
    @JsonProperty("V7")
    private Double v7;

    @NotNull(message = "Field 'V8' is required")
    @JsonProperty("V8")
    private Double v8;

    @NotNull(message = "Field 'V9' is required")
    @JsonProperty("V9")
    private Double v9;

    @NotNull(message = "Field 'V10' is required")
    @JsonProperty("V10")
    private Double v10;

    @NotNull(message = "Field 'V11' is required")
    @JsonProperty("V11")
    private Double v11;

    @NotNull(message = "Field 'V12' is required")
    @JsonProperty("V12")
    private Double v12;

    @NotNull(message = "Field 'V13' is required")
    @JsonProperty("V13")
    private Double v13;

    @NotNull(message = "Field 'V14' is required")
    @JsonProperty("V14")
    private Double v14;

    @NotNull(message = "Field 'V15' is required")
    @JsonProperty("V15")
    private Double v15;

    @NotNull(message = "Field 'V16' is required")
    @JsonProperty("V16")
    private Double v16;

    @NotNull(message = "Field 'V17' is required")
    @JsonProperty("V17")
    private Double v17;

    @NotNull(message = "Field 'V18' is required")
    @JsonProperty("V18")
    private Double v18;

    @NotNull(message = "Field 'V19' is required")
    @JsonProperty("V19")
    private Double v19;

    @NotNull(message = "Field 'V20' is required")
    @JsonProperty("V20")
    private Double v20;

    @NotNull(message = "Field 'V21' is required")
    @JsonProperty("V21")
    private Double v21;

    @NotNull(message = "Field 'V22' is required")
    @JsonProperty("V22")
    private Double v22;

    @NotNull(message = "Field 'V23' is required")
    @JsonProperty("V23")
    private Double v23;

    @NotNull(message = "Field 'V24' is required")
    @JsonProperty("V24")
    private Double v24;

    @NotNull(message = "Field 'V25' is required")
    @JsonProperty("V25")
    private Double v25;

    @NotNull(message = "Field 'V26' is required")
    @JsonProperty("V26")
    private Double v26;

    @NotNull(message = "Field 'V27' is required")
    @JsonProperty("V27")
    private Double v27;

    @NotNull(message = "Field 'V28' is required")
    @JsonProperty("V28")
    private Double v28;

    @NotNull(message = "Field 'Amount' is required")
    @DecimalMin(value = "0.0", message = "Field 'Amount' must be greater than or equal to 0.0")
    @JsonProperty("Amount")
    private Double amount;

    public TransactionFeaturesDto() {
    }

    @JsonIgnore
    @AssertTrue(message = "Feature values must be finite numeric values (NaN and Infinity are not permitted)")
    public boolean isFiniteNumeric() {
        return Stream.of(
            time, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10,
            v11, v12, v13, v14, v15, v16, v17, v18, v19, v20,
            v21, v22, v23, v24, v25, v26, v27, v28, amount
        ).filter(Objects::nonNull).allMatch(Double::isFinite);
    }

    // Getters and Setters
    public Double getTime() { return time; }
    public void setTime(Double time) { this.time = time; }

    public Double getV1() { return v1; }
    public void setV1(Double v1) { this.v1 = v1; }

    public Double getV2() { return v2; }
    public void setV2(Double v2) { this.v2 = v2; }

    public Double getV3() { return v3; }
    public void setV3(Double v3) { this.v3 = v3; }

    public Double getV4() { return v4; }
    public void setV4(Double v4) { this.v4 = v4; }

    public Double getV5() { return v5; }
    public void setV5(Double v5) { this.v5 = v5; }

    public Double getV6() { return v6; }
    public void setV6(Double v6) { this.v6 = v6; }

    public Double getV7() { return v7; }
    public void setV7(Double v7) { this.v7 = v7; }

    public Double getV8() { return v8; }
    public void setV8(Double v8) { this.v8 = v8; }

    public Double getV9() { return v9; }
    public void setV9(Double v9) { this.v9 = v9; }

    public Double getV10() { return v10; }
    public void setV10(Double v10) { this.v10 = v10; }

    public Double getV11() { return v11; }
    public void setV11(Double v11) { this.v11 = v11; }

    public Double getV12() { return v12; }
    public void setV12(Double v12) { this.v12 = v12; }

    public Double getV13() { return v13; }
    public void setV13(Double v13) { this.v13 = v13; }

    public Double getV14() { return v14; }
    public void setV14(Double v14) { this.v14 = v14; }

    public Double getV15() { return v15; }
    public void setV15(Double v15) { this.v15 = v15; }

    public Double getV16() { return v16; }
    public void setV16(Double v16) { this.v16 = v16; }

    public Double getV17() { return v17; }
    public void setV17(Double v17) { this.v17 = v17; }

    public Double getV18() { return v18; }
    public void setV18(Double v18) { this.v18 = v18; }

    public Double getV19() { return v19; }
    public void setV19(Double v19) { this.v19 = v19; }

    public Double getV20() { return v20; }
    public void setV20(Double v20) { this.v20 = v20; }

    public Double getV21() { return v21; }
    public void setV21(Double v21) { this.v21 = v21; }

    public Double getV22() { return v22; }
    public void setV22(Double v22) { this.v22 = v22; }

    public Double getV23() { return v23; }
    public void setV23(Double v23) { this.v23 = v23; }

    public Double getV24() { return v24; }
    public void setV24(Double v24) { this.v24 = v24; }

    public Double getV25() { return v25; }
    public void setV25(Double v25) { this.v25 = v25; }

    public Double getV26() { return v26; }
    public void setV26(Double v26) { this.v26 = v26; }

    public Double getV27() { return v27; }
    public void setV27(Double v27) { this.v27 = v27; }

    public Double getV28() { return v28; }
    public void setV28(Double v28) { this.v28 = v28; }

    public Double getAmount() { return amount; }
    public void setAmount(Double amount) { this.amount = amount; }
}
