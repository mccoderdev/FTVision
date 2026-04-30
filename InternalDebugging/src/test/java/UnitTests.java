/*
 *
 * Copyright 2026 MC_Coder (mccoderdev)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 */

import net.mccoder.ftvision.transform.Transformer;
import net.mccoder.ftvision.transform.Vec2;

import org.junit.Test;

public class UnitTests {

    @Test
    public void runOpMode() {
        Transformer transformer = new Transformer(
            320,
            240,
            69,
            42,
            36.0,
            0.0f,
            0.0f,
            0.0f,
            0.0f,
            0.0f
        );

        System.out.println(transformer.calculatePosition(
            new Vec2(160, 120),
            0.0f,
            0.0f,
            0
        ));

        System.out.println(transformer.calculatePosition(
                new Vec2(160, 239),
                0.0f,
                0.0f,
                0
        ));

        System.out.println(transformer.calculatePosition(
                new Vec2(240, 239),
                0.0f,
                0.0f,
                0
        ));
    }
}
